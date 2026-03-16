"""Script 06: Rate scraped articles using the best model and generate reports."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.database import Database
from src.models.tfidf_models import TfidfClassifier
from src.models.transformer import TransformerClassifier
from src.models.llm_classifier import LLMClassifier
from src.rating.pipeline import rate_articles
from src.rating.report import export_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_model(model_name: str, model_dir: str):
    """Load a model by name."""
    if model_name.startswith("tfidf_"):
        clf_type = model_name.replace("tfidf_", "")
        model = TfidfClassifier(classifier_type=clf_type)
        model.load(model_dir)
        return model
    elif model_name.startswith("transformer_"):
        model = TransformerClassifier()
        model.load(model_dir)
        return model
    elif model_name.startswith("llm_"):
        return LLMClassifier()
    else:
        raise ValueError(f"Unknown model: {model_name}")


def main():
    parser = argparse.ArgumentParser(description="Rate articles and generate reports")
    parser.add_argument("--model", default="tfidf_logistic_regression",
                        help="Model to use for rating")
    parser.add_argument("--model-dir", default="data/models")
    parser.add_argument("--db", default="data/fake_news.db")
    parser.add_argument("--confidence-threshold", type=float, default=0.7)
    parser.add_argument("--output", default="data/ratings/report")
    parser.add_argument("--format", default="csv", choices=["csv", "json"])
    args = parser.parse_args()

    db = Database(args.db)

    # Load model
    logger.info(f"Loading model: {args.model}")
    model = load_model(args.model, args.model_dir)

    # Rate articles
    stats = rate_articles(model, db, confidence_threshold=args.confidence_threshold)
    logger.info(f"Rating stats: {stats}")

    # Generate reports
    logger.info("Generating reports...")
    export_report(db, output_path=args.output, format=args.format)

    logger.info("Done!")


if __name__ == "__main__":
    main()
