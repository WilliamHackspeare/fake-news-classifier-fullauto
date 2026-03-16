"""Script 02: Load external datasets, normalize, preprocess, and create splits."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.database import Database
from src.data.normalize import load_liar_dataset, load_isot_dataset
from src.data.preprocess import prepare_dataset
from src.data.splits import create_splits, print_split_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build dataset from scraped data and external datasets")
    parser.add_argument("--db", default="data/fake_news.db", help="Database path")
    parser.add_argument("--liar-path", default=None, help="Path to LIAR dataset TSV file")
    parser.add_argument("--isot-true", default=None, help="Path to ISOT True.csv")
    parser.add_argument("--isot-fake", default=None, help="Path to ISOT Fake.csv")
    parser.add_argument("--model-type", default="tfidf", choices=["tfidf", "transformer"],
                        help="Preprocessing type")
    parser.add_argument("--label-type", default="label", choices=["label", "binary_label"],
                        help="Label column (5-class or binary)")
    parser.add_argument("--output-dir", default="data/processed", help="Output directory for splits")
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    args = parser.parse_args()

    db = Database(args.db)

    # Load external datasets
    if args.liar_path:
        logger.info("Loading LIAR dataset...")
        load_liar_dataset(args.liar_path, db)

    if args.isot_true and args.isot_fake:
        logger.info("Loading ISOT dataset...")
        load_isot_dataset(args.isot_true, args.isot_fake, db)

    # Check what we have
    counts = db.get_fact_check_count()
    logger.info(f"Fact check counts by source: {counts}")
    total = sum(counts.values())
    logger.info(f"Total fact checks: {total}")

    if total == 0:
        logger.error("No data in database. Run 01_scrape_factcheck.py first or provide external datasets.")
        return

    # Prepare dataset
    logger.info(f"Preparing dataset (preprocessing: {args.model_type})...")
    df = prepare_dataset(db, for_model=args.model_type)
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Label distribution:\n{df[args.label_type].value_counts()}")

    # Create splits
    logger.info("Creating train/val/test splits...")
    train, val, test = create_splits(
        df,
        label_col=args.label_type,
        test_size=args.test_size,
        val_size=args.val_size,
    )
    print_split_stats(train, val, test, args.label_type)

    # Save splits
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_parquet(output_dir / "train.parquet", index=False)
    val.to_parquet(output_dir / "val.parquet", index=False)
    test.to_parquet(output_dir / "test.parquet", index=False)
    logger.info(f"Splits saved to {output_dir}/")


if __name__ == "__main__":
    main()
