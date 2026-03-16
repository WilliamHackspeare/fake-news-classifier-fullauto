"""Reuters news scraper."""

import logging
from datetime import datetime

from bs4 import BeautifulSoup

from src.scrapers.news.base import BaseNewsScraper

logger = logging.getLogger(__name__)


class ReutersScraper(BaseNewsScraper):
    """Scrape articles from Reuters."""

    def __init__(self, **kwargs):
        super().__init__(
            base_url="https://www.reuters.com",
            outlet_name="reuters",
            **kwargs,
        )

    def get_article_urls(self, max_articles: int = 100) -> list[str]:
        urls = []
        sections = ["/world/", "/business/", "/technology/", "/markets/"]

        for section in sections:
            if len(urls) >= max_articles:
                break
            soup = self.fetch(f"{self.base_url}{section}")
            if soup is None:
                continue

            for link in soup.find_all("a", href=True):
                href = link["href"]
                # Reuters article URLs typically have date patterns
                if any(s in href for s in sections) and len(href.split("/")) > 3:
                    full_url = href if href.startswith("http") else f"{self.base_url}{href}"
                    if full_url not in urls and full_url != f"{self.base_url}{section}":
                        urls.append(full_url)

        return urls[:max_articles]

    def parse_article(self, soup: BeautifulSoup, url: str) -> dict | None:
        try:
            headline_el = soup.select_one("h1, [data-testid='Heading']")
            headline = headline_el.get_text(strip=True) if headline_el else ""

            body_el = soup.select_one(
                "[data-testid='paragraph'], article .article-body, .StandardArticleBody_body"
            )
            if not body_el:
                # Try getting all paragraphs in article
                paragraphs = soup.select("article p, .article-body p")
                body = "\n".join(p.get_text(strip=True) for p in paragraphs)
            else:
                body = body_el.get_text(separator="\n", strip=True)

            author_el = soup.select_one(
                "[data-testid='AuthorName'], .BylineBar_byline, .author-name"
            )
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
