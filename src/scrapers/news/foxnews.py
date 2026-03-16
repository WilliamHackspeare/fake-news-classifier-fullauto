"""Fox News scraper."""

import logging
from datetime import datetime

from bs4 import BeautifulSoup

from src.scrapers.news.base import BaseNewsScraper

logger = logging.getLogger(__name__)


class FoxNewsScraper(BaseNewsScraper):
    """Scrape articles from Fox News."""

    def __init__(self, **kwargs):
        super().__init__(
            base_url="https://www.foxnews.com",
            outlet_name="foxnews",
            **kwargs,
        )

    def get_article_urls(self, max_articles: int = 100) -> list[str]:
        urls = []
        sections = ["/politics", "/us", "/world", "/science", "/tech"]

        for section in sections:
            if len(urls) >= max_articles:
                break
            soup = self.fetch(f"{self.base_url}{section}")
            if soup is None:
                continue

            for link in soup.find_all("a", href=True):
                href = link["href"]
                # Fox News articles typically have long slugged URLs
                if any(s in href for s in sections) and len(href) > 40:
                    full_url = href if href.startswith("http") else f"{self.base_url}{href}"
                    if full_url not in urls:
                        urls.append(full_url)

        return urls[:max_articles]

    def parse_article(self, soup: BeautifulSoup, url: str) -> dict | None:
        try:
            headline_el = soup.select_one("h1, .headline")
            headline = headline_el.get_text(strip=True) if headline_el else ""

            paragraphs = soup.select(
                ".article-body p, .body-text p, article p"
            )
            body = "\n".join(p.get_text(strip=True) for p in paragraphs)

            author_el = soup.select_one(".author-byline a, .article-meta .author")
            author = author_el.get_text(strip=True) if author_el else ""

            date_published = None
            time_el = soup.select_one("time[datetime]")
            if time_el:
                try:
                    date_published = datetime.fromisoformat(
                        time_el["datetime"].replace("Z", "+00:00")
                    )
                except (ValueError, KeyError):
                    pass

            if not headline:
                return None

            return {
                "headline": headline,
                "body": body[:5000],
                "author": author,
                "url": url,
                "date_published": date_published,
            }
        except Exception as e:
            logger.error(f"Error parsing {url}: {e}")
            return None
