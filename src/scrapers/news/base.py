"""Abstract base class for news outlet scrapers."""

import logging
import random
import time
from abc import ABC, abstractmethod
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from src.data.database import Database

logger = logging.getLogger(__name__)


class BaseNewsScraper(ABC):
    """Base class for scraping news articles from outlets."""

    def __init__(
        self,
        base_url: str,
        outlet_name: str,
        delay: float = 2.0,
        max_retries: int = 3,
        timeout: int = 30,
        user_agents: list[str] | None = None,
        db: Database | None = None,
        respect_robots: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.outlet_name = outlet_name
        self.respect_robots = respect_robots
        self.delay = delay
        self.max_retries = max_retries
        self.timeout = timeout
        self.user_agents = user_agents or [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        ]
        self.db = db or Database()
        self.session = requests.Session()
        self._last_request_time = 0.0
        self._robot_parser = None
        self._scraped_urls: set[str] = set()

    def _get_user_agent(self) -> str:
        return random.choice(self.user_agents)

    def _check_robots(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        if self._robot_parser is None:
            self._robot_parser = RobotFileParser()
            try:
                self._robot_parser.set_url(f"{self.base_url}/robots.txt")
                self._robot_parser.read()
            except Exception:
                return True
        return self._robot_parser.can_fetch(self._get_user_agent(), url)

    def _rate_limit(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed + random.uniform(0, 0.5))
        self._last_request_time = time.time()

    def fetch(self, url: str) -> BeautifulSoup | None:
        if url in self._scraped_urls:
            return None
        if not self._check_robots(url):
            logger.warning(f"Blocked by robots.txt: {url}")
            return None

        for attempt in range(self.max_retries):
            self._rate_limit()
            try:
                headers = {"User-Agent": self._get_user_agent()}
                response = self.session.get(url, headers=headers, timeout=self.timeout)
                response.raise_for_status()
                self._scraped_urls.add(url)
                return BeautifulSoup(response.text, "lxml")
            except requests.RequestException as e:
                wait = 2 ** attempt
                logger.warning(f"Request failed (attempt {attempt + 1}): {e}")
                time.sleep(wait)

        return None

    @abstractmethod
    def get_article_urls(self, max_articles: int = 100) -> list[str]:
        """Get URLs of recent articles."""
        ...

    @abstractmethod
    def parse_article(self, soup: BeautifulSoup, url: str) -> dict | None:
        """Parse article page. Return dict with headline, body, author, date_published, url."""
        ...

    def scrape(self, max_articles: int = 100) -> int:
        """Scrape articles and store in database. Returns count of new articles."""
        logger.info(f"Scraping {self.outlet_name} (max {max_articles} articles)")
        urls = self.get_article_urls(max_articles)
        logger.info(f"Found {len(urls)} article URLs")

        inserted = 0
        for url in urls[:max_articles]:
            soup = self.fetch(url)
            if soup is None:
                continue
            parsed = self.parse_article(soup, url)
            if parsed and parsed.get("headline"):
                parsed["outlet"] = self.outlet_name
                self.db.add_news_article(**parsed)
                inserted += 1

        logger.info(f"Inserted {inserted} articles from {self.outlet_name}")
        return inserted
