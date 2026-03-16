"""Abstract base scraper with rate limiting, robots.txt, and retry logic."""

import logging
import random
import time
from abc import ABC, abstractmethod
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from src.data.database import Database, Rating

logger = logging.getLogger(__name__)


class BaseScraper(ABC):
    """Base class for all scrapers with built-in politeness."""

    def __init__(
        self,
        base_url: str,
        delay: float = 2.0,
        max_retries: int = 3,
        retry_backoff: float = 2.0,
        timeout: int = 30,
        user_agents: list[str] | None = None,
        db: Database | None = None,
        respect_robots: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.respect_robots = respect_robots
        self.delay = delay
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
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
        """Check if URL is allowed by robots.txt."""
        if not self.respect_robots:
            return True
        if self._robot_parser is None:
            self._robot_parser = RobotFileParser()
            robots_url = f"{self.base_url}/robots.txt"
            try:
                self._robot_parser.set_url(robots_url)
                self._robot_parser.read()
            except Exception:
                logger.warning(f"Could not fetch robots.txt from {robots_url}, proceeding anyway")
                return True
        return self._robot_parser.can_fetch(self._get_user_agent(), url)

    def _rate_limit(self):
        """Enforce minimum delay between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.delay:
            sleep_time = self.delay - elapsed + random.uniform(0, 0.5)
            time.sleep(sleep_time)
        self._last_request_time = time.time()

    def fetch(self, url: str) -> BeautifulSoup | None:
        """Fetch a URL with rate limiting, retries, and robots.txt checking."""
        if url in self._scraped_urls:
            logger.debug(f"Already scraped: {url}")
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
                wait = self.retry_backoff ** attempt
                logger.warning(f"Request failed (attempt {attempt + 1}): {e}. Retrying in {wait}s")
                time.sleep(wait)

        logger.error(f"Failed to fetch after {self.max_retries} retries: {url}")
        return None

    @abstractmethod
    def get_listing_urls(self, num_pages: int = 10) -> list[str]:
        """Return URLs of individual fact-check articles from listing pages."""
        ...

    @abstractmethod
    def parse_article(self, soup: BeautifulSoup, url: str) -> dict | None:
        """Parse a single fact-check article page. Return dict with:
        - claim_text: str
        - article_text: str (optional)
        - original_rating: str
        - normalized_rating: Rating
        - url: str
        - date_published: datetime | None
        """
        ...

    @abstractmethod
    def normalize_rating(self, original_rating: str) -> Rating | None:
        """Map source-specific rating to unified Rating enum."""
        ...

    def scrape(self, num_pages: int = 10) -> int:
        """Run the full scrape pipeline. Returns count of new records."""
        logger.info(f"Starting scrape of {self.base_url} ({num_pages} pages)")
        urls = self.get_listing_urls(num_pages)
        logger.info(f"Found {len(urls)} article URLs")

        records = []
        for url in urls:
            soup = self.fetch(url)
            if soup is None:
                continue
            parsed = self.parse_article(soup, url)
            if parsed and parsed.get("normalized_rating"):
                records.append(parsed)

        if records:
            inserted = self.db.add_fact_checks_bulk(records)
            logger.info(f"Inserted {inserted} new fact checks from {self.source_name}")
            return inserted
        return 0

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Short name for this source (e.g., 'snopes', 'politifact')."""
        ...
