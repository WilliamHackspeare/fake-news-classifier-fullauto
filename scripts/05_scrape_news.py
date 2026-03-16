"""Script 05: Scrape news articles from configured outlets."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.database import Database
from src.scrapers.news.reuters import ReutersScraper
from src.scrapers.news.bbc import BBCScraper
from src.scrapers.news.foxnews import FoxNewsScraper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

SCRAPERS = {
    "reuters": ReutersScraper,
    "bbc": BBCScraper,
    "foxnews": FoxNewsScraper,
}


def main():
    parser = argparse.ArgumentParser(description="Scrape news articles")
    parser.add_argument(
        "--outlets",
        nargs="+",
        default=list(SCRAPERS.keys()),
        choices=list(SCRAPERS.keys()),
        help="Which outlets to scrape",
    )
    parser.add_argument("--max-articles", type=int, default=100, help="Max articles per outlet")
    parser.add_argument("--delay", type=float, default=2.0, help="Delay between requests")
    parser.add_argument("--db", default="data/fake_news.db", help="Database path")
    args = parser.parse_args()

    db = Database(args.db)
    total = 0

    for outlet in args.outlets:
        logger.info(f"--- Scraping {outlet} ---")
        scraper_cls = SCRAPERS[outlet]
        scraper = scraper_cls(delay=args.delay, db=db)
        count = scraper.scrape(max_articles=args.max_articles)
        total += count

    logger.info(f"\nTotal new articles scraped: {total}")


if __name__ == "__main__":
    main()
