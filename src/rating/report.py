"""Generate reliability reports per news outlet."""

import csv
import json
import logging
from pathlib import Path

import pandas as pd
from sqlalchemy import func

from src.data.database import Database, NewsArticle, Rating

logger = logging.getLogger(__name__)


def generate_outlet_report(db: Database) -> pd.DataFrame:
    """Generate per-outlet reliability scores."""
    session = db.get_session()
    try:
        rated = (
            session.query(NewsArticle)
            .filter(NewsArticle.predicted_rating.isnot(None))
            .all()
        )

        if not rated:
            logger.warning("No rated articles found")
            return pd.DataFrame()

        records = []
        for article in rated:
            rating_value = article.predicted_rating.value if article.predicted_rating else None
            records.append({
                "outlet": article.outlet,
                "headline": article.headline,
                "url": article.url,
                "rating": rating_value,
                "confidence": article.confidence,
                "model": article.model_used,
                "date": article.date_published,
            })

        df = pd.DataFrame(records)

        # Rating to numeric score (0=false, 4=true)
        rating_scores = {
            "false": 0, "mostly_false": 1, "mixed": 2, "mostly_true": 3, "true": 4
        }
        df["score"] = df["rating"].map(rating_scores)

        # Per-outlet summary
        summary = df.groupby("outlet").agg(
            total_articles=("score", "count"),
            avg_score=("score", "mean"),
            avg_confidence=("confidence", "mean"),
            pct_reliable=("score", lambda x: (x >= 3).mean()),
            pct_unreliable=("score", lambda x: (x <= 1).mean()),
            pct_mixed=("score", lambda x: ((x == 2)).mean()),
        ).round(4)

        summary = summary.sort_values("avg_score", ascending=False)

        print("\n" + "=" * 80)
        print("OUTLET RELIABILITY REPORT")
        print("=" * 80)
        print(summary.to_string())
        print(f"\nScore scale: 0 (false) to 4 (true)")

        return summary

    finally:
        session.close()


def get_flagged_articles(db: Database, min_confidence: float = 0.8) -> pd.DataFrame:
    """Get articles flagged as false or mostly false with high confidence."""
    session = db.get_session()
    try:
        flagged = (
            session.query(NewsArticle)
            .filter(
                NewsArticle.predicted_rating.in_([Rating.FALSE, Rating.MOSTLY_FALSE]),
                NewsArticle.confidence >= min_confidence,
            )
            .order_by(NewsArticle.confidence.desc())
            .all()
        )

        records = []
        for article in flagged:
            records.append({
                "outlet": article.outlet,
                "headline": article.headline,
                "url": article.url,
                "rating": article.predicted_rating.value,
                "confidence": article.confidence,
                "model": article.model_used,
            })

        df = pd.DataFrame(records)
        if not df.empty:
            print(f"\n{'=' * 80}")
            print(f"FLAGGED ARTICLES ({len(df)} high-confidence false/mostly-false)")
            print(f"{'=' * 80}")
            for _, row in df.iterrows():
                print(f"  [{row['confidence']:.2f}] [{row['rating']}] {row['outlet']}: {row['headline'][:80]}")
                print(f"    {row['url']}")

        return df

    finally:
        session.close()


def export_report(
    db: Database,
    output_path: str = "data/ratings/report",
    format: str = "csv",
):
    """Export full report to CSV or JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    summary = generate_outlet_report(db)
    flagged = get_flagged_articles(db)

    if format == "csv":
        summary.to_csv(f"{path}_summary.csv")
        if not flagged.empty:
            flagged.to_csv(f"{path}_flagged.csv", index=False)
        logger.info(f"Reports exported to {path}_summary.csv and {path}_flagged.csv")
    elif format == "json":
        summary.to_json(f"{path}_summary.json", orient="index", indent=2)
        if not flagged.empty:
            flagged.to_json(f"{path}_flagged.json", orient="records", indent=2)
        logger.info(f"Reports exported to {path}_summary.json and {path}_flagged.json")

    return summary, flagged
