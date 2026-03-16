"""Scraper for Snopes fact-check articles."""

import logging
import re
from datetime import datetime

from bs4 import BeautifulSoup

from src.data.database import Rating
from src.scrapers.base import BaseScraper

logger = logging.getLogger(__name__)

# Snopes rating → normalized rating mapping
RATING_MAP = {
    "true": Rating.TRUE,
    "mostly true": Rating.MOSTLY_TRUE,
    "mixture": Rating.MIXED,
    "mostly false": Rating.MOSTLY_FALSE,
    "false": Rating.FALSE,
    "unproven": Rating.MIXED,
    "outdated": Rating.MIXED,
    "miscaptioned": Rating.MOSTLY_FALSE,
    "correct attribution": Rating.TRUE,
    "misattributed": Rating.FALSE,
    "legend": Rating.MIXED,
    "scam": Rating.FALSE,
    "labeled satire": Rating.MIXED,
}


class SnopesScraper(BaseScraper):
    """Scrape fact-check articles from Snopes."""

    def __init__(self, **kwargs):
        super().__init__(base_url="https://www.snopes.com", **kwargs)

    @property
    def source_name(self) -> str:
        return "snopes"

    def get_listing_urls(self, num_pages: int = 10) -> list[str]:
        urls = []
        for page in range(1, num_pages + 1):
            listing_url = f"{self.base_url}/fact-check/?pagenum={page}"
            soup = self.fetch(listing_url)
            if soup is None:
                continue

            # Snopes lists fact-check articles with links
            for link in soup.select("a.outer_article_link_wrapper"):
                href = link.get("href")
                if href and "/fact-check/" in href:
                    full_url = href if href.startswith("http") else f"{self.base_url}{href}"
                    if full_url not in urls:
                        urls.append(full_url)

            # Alternative selector: any fact-check link
            for link in soup.find_all("a", href=True):
                href = link["href"]
                if "/fact-check/" in href and href != listing_url and href != f"{self.base_url}/fact-check/":
                    full_url = href if href.startswith("http") else f"{self.base_url}{href}"
                    if full_url not in urls and "pagenum" not in full_url:
                        urls.append(full_url)

        return urls

    def parse_article(self, soup: BeautifulSoup, url: str) -> dict | None:
        try:
            # Extract claim
            claim_el = soup.select_one(".claim_cont, .claim-text, [class*='claim']")
            claim_text = claim_el.get_text(strip=True) if claim_el else ""

            # Extract rating - get text from rating_title_wrap, strip "About this rating"
            original_rating = ""
            rating_el = soup.select_one(".rating_title_wrap")
            if rating_el:
                raw = rating_el.get_text(strip=True)
                # Remove "About this rating" suffix
                raw = raw.replace("About this rating", "").strip()
                original_rating = raw.lower()
            if not original_rating:
                rating_el = soup.select_one(".rating-label, [class*='rating_title']")
                if rating_el:
                    original_rating = rating_el.get_text(strip=True).lower()

            # Extract article body
            body_el = soup.select_one(
                ".single-body, .article-text, article .content-section"
            )
            article_text = body_el.get_text(separator="\n", strip=True) if body_el else ""

            # Extract date
            date_published = None
            date_el = soup.select_one("time[datetime], .publish-date, .date")
            if date_el:
                dt_str = date_el.get("datetime") or date_el.get_text(strip=True)
                try:
                    date_published = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                except (ValueError, AttributeError):
                    pass

            if not claim_text and not article_text:
                logger.debug(f"No content found at {url}")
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
        return RATING_MAP.get(cleaned)
