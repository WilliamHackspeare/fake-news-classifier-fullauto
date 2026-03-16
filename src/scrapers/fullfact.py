"""Scraper for Full Fact (UK-based fact-checker)."""

import logging
from datetime import datetime

from bs4 import BeautifulSoup

from src.data.database import Rating
from src.scrapers.base import BaseScraper

logger = logging.getLogger(__name__)

# FullFact uses more nuanced verdicts; map to our scale
# Ordered from most specific to least specific for substring matching
RATING_MAP = [
    ("this is incorrect", Rating.FALSE),
    ("this is wrong", Rating.FALSE),
    ("this is false", Rating.FALSE),
    ("this is misleading", Rating.MOSTLY_FALSE),
    ("this needs context", Rating.MIXED),
    ("this is accurate", Rating.TRUE),
    ("this is correct", Rating.TRUE),
    ("mostly correct", Rating.MOSTLY_TRUE),
    ("partly correct", Rating.MIXED),
    ("unsubstantiated", Rating.MIXED),
    ("needs context", Rating.MIXED),
    ("misleading", Rating.MOSTLY_FALSE),
    ("incorrect", Rating.FALSE),
    ("false", Rating.FALSE),
    ("accurate", Rating.TRUE),
    ("correct", Rating.TRUE),
]


class FullFactScraper(BaseScraper):
    """Scrape fact-check articles from Full Fact."""

    def __init__(self, **kwargs):
        super().__init__(base_url="https://fullfact.org", **kwargs)

    @property
    def source_name(self) -> str:
        return "fullfact"

    def get_listing_urls(self, num_pages: int = 10) -> list[str]:
        urls = []
        for page in range(1, num_pages + 1):
            listing_url = f"{self.base_url}/latest?page={page}"
            soup = self.fetch(listing_url)
            if soup is None:
                continue

            for link in soup.select("a[href*='/online/'], a[href*='/health/'], a[href*='/economy/'], a[href*='/law/'], a[href*='/education/']"):
                href = link.get("href")
                if href:
                    full_url = href if href.startswith("http") else f"{self.base_url}{href}"
                    if full_url not in urls:
                        urls.append(full_url)

            # Broader fallback
            if not urls:
                for link in soup.select(".card a, article a"):
                    href = link.get("href")
                    if href and href != "/" and "page=" not in href:
                        full_url = (
                            href if href.startswith("http") else f"{self.base_url}{href}"
                        )
                        if full_url not in urls:
                            urls.append(full_url)

        return urls

    def parse_article(self, soup: BeautifulSoup, url: str) -> dict | None:
        try:
            # Extract claim
            claim_el = soup.select_one("h1, .claim-text, .page-header__claim")
            claim_text = claim_el.get_text(strip=True) if claim_el else ""

            # Extract verdict
            original_rating = ""
            verdict_el = soup.select_one(
                ".verdict, .conclusion, [class*='verdict'], [class*='conclusion']"
            )
            if verdict_el:
                original_rating = verdict_el.get_text(strip=True).lower()

            # Extract body
            body_el = soup.select_one(
                ".cms-content, .article-content, article .content"
            )
            article_text = body_el.get_text(separator="\n", strip=True) if body_el else ""

            # Extract date
            date_published = None
            date_el = soup.select_one("time[datetime], .date, .published-date")
            if date_el:
                dt_str = date_el.get("datetime") or date_el.get_text(strip=True)
                try:
                    date_published = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                except (ValueError, AttributeError):
                    pass

            if not claim_text and not article_text:
                return None

            normalized = self.normalize_rating(original_rating)
            if normalized is None:
                logger.debug(f"Unknown rating '{original_rating}' at {url}")
                return None

            return {
                "source": self.source_name,
                "claim_text": claim_text or article_text[:500],
                "article_text": article_text[:5000],
                "original_rating": original_rating,
                "normalized_rating": normalized,
                "url": url,
                "date_published": date_published,
            }
        except Exception as e:
            logger.error(f"Error parsing {url}: {e}")
            return None

    def normalize_rating(self, original_rating: str) -> Rating | None:
        cleaned = original_rating.strip().lower()
        # Try exact match first, then substring (list is ordered most-specific-first)
        for key, rating in RATING_MAP:
            if cleaned == key:
                return rating
        for key, rating in RATING_MAP:
            if key in cleaned:
                return rating
        return None
