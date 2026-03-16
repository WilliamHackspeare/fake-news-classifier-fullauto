"""Script 01: Scrape fact-checking sites for labeled data."""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.database import Database
from src.scrapers.snopes import SnopesScraper
from src.scrapers.politifact import PolitifactScraper
from src.scrapers.fullfact import FullFactScraper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

SCRAPERS = {
    "snopes": SnopesScraper,
    "politifact": PolitifactScraper,
    "fullfact": FullFactScraper,
}


def main():
    parser = argparse.ArgumentParser(description="Scrape fact-checking sites")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=list(SCRAPERS.keys()),
        choices=list(SCRAPERS.keys()),
        help="Which sources to scrape",
    )
    parser.add_argument("--pages", type=int, default=10, help="Number of listing pages per source")
    parser.add_argument("--delay", type=float, default=2.0, help="Delay between requests (seconds)")
    parser.add_argument("--db", default="data/fake_news.db", help="Database path")
    args = parser.parse_args()

    db = Database(args.db)
    total = 0

    for source in args.sources:
        logger.info(f"--- Scraping {source} ---")
        scraper_cls = SCRAPERS[source]
        scraper = scraper_cls(delay=args.delay, db=db)
        count = scraper.scrape(num_pages=args.pages)
        total += count
        logger.info(f"{source}: {count} new fact checks")

    logger.info(f"\nTotal new fact checks: {total}")
    logger.info(f"Database totals by source: {db.get_fact_check_count()}")
    logger.info(f"Rating distribution: {db.get_rating_distribution()}")


if __name__ == "__main__":
    main()
