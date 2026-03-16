"""Scraper for PolitiFact Truth-O-Meter ratings."""

import logging
from datetime import datetime

from bs4 import BeautifulSoup

from src.data.database import Rating
from src.scrapers.base import BaseScraper

logger = logging.getLogger(__name__)

RATING_MAP = {
    "true": Rating.TRUE,
    "mostly true": Rating.MOSTLY_TRUE,
    "mostly-true": Rating.MOSTLY_TRUE,
    "half true": Rating.MIXED,
    "half-true": Rating.MIXED,
    "barely true": Rating.MOSTLY_FALSE,
    "barely-true": Rating.MOSTLY_FALSE,
    "mostly false": Rating.MOSTLY_FALSE,
    "mostly-false": Rating.MOSTLY_FALSE,
    "false": Rating.FALSE,
    "pants on fire": Rating.FALSE,
    "pants-on-fire": Rating.FALSE,
    "full flop": Rating.MIXED,
    "half flip": Rating.MIXED,
    "no flip": Rating.TRUE,
}


class PolitifactScraper(BaseScraper):
    """Scrape fact-check articles from PolitiFact."""

    def __init__(self, **kwargs):
        super().__init__(base_url="https://www.politifact.com", **kwargs)

    @property
    def source_name(self) -> str:
        return "politifact"

    def get_listing_urls(self, num_pages: int = 10) -> list[str]:
        urls = []
        for page in range(1, num_pages + 1):
            listing_url = f"{self.base_url}/factchecks/list/?page={page}"
            soup = self.fetch(listing_url)
            if soup is None:
                continue

            # PolitiFact listing page structure
            for item in soup.select(".o-listicle__item a, .m-statement__quote a"):
                href = item.get("href")
                if href and "/factchecks/" in href:
                    full_url = href if href.startswith("http") else f"{self.base_url}{href}"
                    if full_url not in urls:
                        urls.append(full_url)

            # Fallback: any link under factchecks
            if not urls:
                for link in soup.find_all("a", href=True):
                    href = link["href"]
                    if "/factchecks/" in href and "page=" not in href and "list" not in href:
                        full_url = (
                            href if href.startswith("http") else f"{self.base_url}{href}"
                        )
                        if full_url not in urls:
                            urls.append(full_url)

        return urls

    def parse_article(self, soup: BeautifulSoup, url: str) -> dict | None:
        try:
            # Extract statement/claim
            claim_el = soup.select_one(
                ".m-statement__quote, .short-on-time, .o-stage__quote"
            )
            claim_text = claim_el.get_text(strip=True) if claim_el else ""

            # Extract rating from the ruling meter image
            # The article's own rating is in img[src*="rulings/"] or img[src*="meter-"][alt]
            original_rating = ""
            # First: look for the ruling image in the article header area
            for img in soup.select('img[src*="rulings/"], img[src*="ruling"]'):
                alt = (img.get("alt") or "").strip().lower()
                if alt and alt in RATING_MAP:
                    original_rating = alt
                    break
            # Fallback: first meter image with a valid rating alt
            if not original_rating:
                for img in soup.select('img[src*="meter-"]'):
                    alt = (img.get("alt") or "").strip().lower()
                    if alt and alt in RATING_MAP:
                        original_rating = alt
                        break

            # Extract article body
            body_el = soup.select_one(
                ".m-textblock, .short-on-time, article .article-text"
            )
            article_text = body_el.get_text(separator="\n", strip=True) if body_el else ""

            # Extract speaker
            speaker_el = soup.select_one(".m-statement__name a, .o-stage__source")
            speaker = speaker_el.get_text(strip=True) if speaker_el else ""
            if speaker and claim_text:
                claim_text = f"{speaker}: {claim_text}"

            # Extract date
            date_published = None
            date_el = soup.select_one("time[datetime], .m-statement__date, .o-stage__date")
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
        cleaned = original_rating.strip().lower().replace("_", " ").replace("-", " ")
        # Try exact match first
        if cleaned in RATING_MAP:
            return RATING_MAP[cleaned]
        # Try with hyphens
        hyphenated = cleaned.replace(" ", "-")
        return RATING_MAP.get(hyphenated)
