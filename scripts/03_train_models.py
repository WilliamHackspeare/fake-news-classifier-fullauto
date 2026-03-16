"""Script 03: Train all models on the prepared dataset."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.models.tfidf_models import TfidfClassifier, train_all_tfidf
from src.models.transformer import TransformerClassifier
from src.models.llm_classifier import LLMClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train classification models")
    parser.add_argument("--data-dir", default="data/processed", help="Directory with train/val/test parquet files")
    parser.add_argument("--model-dir", default="data/models", help="Directory to save models")
    parser.add_argument("--label-col", default="label", choices=["label", "binary_label"])
    parser.add_argument("--skip-tfidf", action="store_true", help="Skip TF-IDF models")
    parser.add_argument("--skip-transformer", action="store_true", help="Skip transformer model")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM classifier")
    parser.add_argument("--transformer-model", default="distilbert-base-uncased")
    parser.add_argument("--transformer-epochs", type=int, default=5)
    parser.add_argument("--llm-sample", type=int, default=None,
                        help="Only classify this many samples with LLM (to limit cost)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading data splits...")
    train = pd.read_parquet(data_dir / "train.parquet")
    val = pd.read_parquet(data_dir / "val.parquet")

    texts_train = train["text"].tolist()
    labels_train = train[args.label_col].tolist()
    texts_val = val["text"].tolist()
    labels_val = val[args.label_col].tolist()

    logger.info(f"Train: {len(texts_train)}, Val: {len(texts_val)}")

    trained_models = []

    # TF-IDF models
    if not args.skip_tfidf:
        logger.info("=== Training TF-IDF models ===")
        tfidf_models = train_all_tfidf(texts_train, labels_train, texts_val, labels_val)
        for model in tfidf_models:
            model.save(str(model_dir))
            trained_models.append(model.name)
        logger.info(f"TF-IDF models trained: {[m.name for m in tfidf_models]}")

    # Transformer
    if not args.skip_transformer:
        logger.info("=== Training Transformer model ===")
        transformer = TransformerClassifier(
            model_name=args.transformer_model,
            epochs=args.transformer_epochs,
        )
        transformer.train(texts_train, labels_train, texts_val, labels_val)
        transformer.save(str(model_dir))
        trained_models.append(transformer.name)

    # LLM (no training needed, but we initialize it)
    if not args.skip_llm:
        logger.info("=== Initializing LLM classifier ===")
        llm = LLMClassifier()
        llm.save(str(model_dir))
        trained_models.append(llm.name)
        logger.info("LLM classifier ready (API-based, no training needed)")

    logger.info(f"\nAll trained models: {trained_models}")
    logger.info(f"Models saved to {model_dir}/")


if __name__ == "__main__":
    main()
