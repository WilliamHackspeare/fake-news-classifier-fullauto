"""Normalize ratings from different fact-check sources to a unified scale."""

import csv
import logging
from pathlib import Path

from src.data.database import Database, Rating

logger = logging.getLogger(__name__)

# LIAR dataset label mapping (6 labels → 5)
LIAR_RATING_MAP = {
    "true": Rating.TRUE,
    "mostly-true": Rating.MOSTLY_TRUE,
    "half-true": Rating.MIXED,
    "barely-true": Rating.MOSTLY_FALSE,
    "false": Rating.FALSE,
    "pants-fire": Rating.FALSE,
}

# ISOT dataset: comes pre-labeled as "Real" or "Fake"
ISOT_RATING_MAP = {
    "real": Rating.TRUE,
    "fake": Rating.FALSE,
}


def load_liar_dataset(tsv_path: str, db: Database) -> int:
    """Load the LIAR dataset (TSV format) into the database.

    LIAR dataset format (tab-separated):
    col0: id, col1: label, col2: statement, col3: subject, col4: speaker,
    col5: speaker_job, col6: state, col7: party, col8: barely_true_count,
    col9: false_count, col10: half_true_count, col11: mostly_true_count,
    col12: pants_on_fire_count, col13: context
    """
    path = Path(tsv_path)
    if not path.exists():
        logger.error(f"LIAR dataset not found at {tsv_path}")
        return 0

    records = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 3:
                continue
            label = row[1].strip().lower()
            statement = row[2].strip()
            speaker = row[4].strip() if len(row) > 4 else ""
            context = row[13].strip() if len(row) > 13 else ""

            normalized = LIAR_RATING_MAP.get(label)
            if normalized is None:
                continue

            claim = f"{speaker}: {statement}" if speaker else statement
            records.append({
                "source": "liar",
                "claim_text": claim,
                "article_text": context,
                "original_rating": label,
                "normalized_rating": normalized,
                "url": f"liar:{row[0]}",
            })

    inserted = db.add_fact_checks_bulk(records)
    logger.info(f"Loaded {inserted} records from LIAR dataset")
    return inserted


def load_isot_dataset(true_csv: str, fake_csv: str, db: Database) -> int:
    """Load the ISOT Fake News Dataset (two CSV files: True.csv, Fake.csv)."""
    total = 0

    for csv_path, label in [(true_csv, "real"), (fake_csv, "fake")]:
        path = Path(csv_path)
        if not path.exists():
            logger.error(f"ISOT file not found: {csv_path}")
            continue

        records = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                title = row.get("title", "").strip()
                text = row.get("text", "").strip()
                date = row.get("date", "").strip()
                subject = row.get("subject", "").strip()

                if not title and not text:
                    continue

                records.append({
                    "source": "isot",
                    "claim_text": title,
                    "article_text": text[:5000],
                    "original_rating": label,
                    "normalized_rating": ISOT_RATING_MAP[label],
                    "url": f"isot:{label}:{i}",
                })

        inserted = db.add_fact_checks_bulk(records)
        logger.info(f"Loaded {inserted} records from ISOT ({label})")
        total += inserted

    return total


def collapse_to_binary(rating: Rating) -> str:
    """Collapse 5-class rating to binary for simpler models."""
    if rating in (Rating.TRUE, Rating.MOSTLY_TRUE):
        return "reliable"
    elif rating in (Rating.MOSTLY_FALSE, Rating.FALSE):
        return "unreliable"
    else:
        return "unreliable"  # mixed → unreliable (conservative)
