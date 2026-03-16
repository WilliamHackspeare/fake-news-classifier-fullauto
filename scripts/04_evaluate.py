"""Script 04: Evaluate and compare all trained models."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.models.tfidf_models import TfidfClassifier, CLASSIFIERS
from src.models.transformer import TransformerClassifier
from src.models.llm_classifier import LLMClassifier
from src.evaluation.compare import compare_models
from src.evaluation.cost_analysis import cost_accuracy_comparison

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate and compare models")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model-dir", default="data/models")
    parser.add_argument("--output", default="data/models/comparison.csv")
    parser.add_argument("--label-col", default="label", choices=["label", "binary_label"])
    parser.add_argument("--skip-tfidf", action="store_true")
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--llm-sample", type=int, default=200,
                        help="Evaluate LLM on this many test samples (cost control)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)

    # Load test set
    test = pd.read_parquet(data_dir / "test.parquet")
    test_texts = test["text"].tolist()
    test_labels = test[args.label_col].tolist()
    logger.info(f"Test set: {len(test_texts)} samples")

    models = []

    # Load TF-IDF models
    if not args.skip_tfidf:
        for clf_type in CLASSIFIERS:
            model = TfidfClassifier(classifier_type=clf_type)
            try:
                model.load(str(model_dir))
                models.append(model)
                logger.info(f"Loaded {model.name}")
            except FileNotFoundError:
                logger.warning(f"Model {model.name} not found, skipping")

    # Load transformer
    if not args.skip_transformer:
        transformer = TransformerClassifier()
        try:
            transformer.load(str(model_dir))
            models.append(transformer)
            logger.info(f"Loaded {transformer.name}")
        except (FileNotFoundError, OSError):
            logger.warning("Transformer model not found, skipping")

    # LLM classifier (uses API, sample to control cost)
    if not args.skip_llm:
        llm = LLMClassifier()
        models.append(llm)
        if args.llm_sample and args.llm_sample < len(test_texts):
            logger.info(f"LLM will be evaluated on {args.llm_sample} samples (cost control)")

    if not models:
        logger.error("No models loaded. Run 03_train_models.py first.")
        return

    # For LLM, use a sample of the test set
    llm_texts = test_texts[:args.llm_sample] if args.llm_sample else test_texts
    llm_labels = test_labels[:args.llm_sample] if args.llm_sample else test_labels

    # Evaluate non-LLM models on full test set, LLM on sample
    from src.evaluation.compare import evaluate_model
    all_results = []

    for model in models:
        if isinstance(model, LLMClassifier):
            metrics = evaluate_model(model, llm_texts, llm_labels)
        else:
            metrics = evaluate_model(model, test_texts, test_labels)
        all_results.append({
            "model": model.name,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
            "precision": metrics["precision_macro"],
            "recall": metrics["recall_macro"],
            "latency_ms": metrics["latency_per_item_ms"],
            "avg_confidence": metrics["avg_confidence"],
        })
        from src.evaluation.metrics import print_metrics
        print_metrics(metrics, model.name)

    results_df = pd.DataFrame(all_results).sort_values("f1_macro", ascending=False)

    print("\n" + "=" * 80)
    print("FINAL MODEL COMPARISON")
    print("=" * 80)
    print(results_df.to_string(index=False, float_format="%.4f"))

    # Cost analysis
    llm_costs = {}
    for model in models:
        if isinstance(model, LLMClassifier):
            llm_costs[model.name] = model.get_cost_estimate()

    if llm_costs:
        cost_accuracy_comparison(results_df, llm_costs)

    # Save results
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output, index=False)
    logger.info(f"Results saved to {output}")

    # Print best model recommendation
    best = results_df.iloc[0]
    print(f"\nBest model: {best['model']} (F1 macro: {best['f1_macro']:.4f})")


if __name__ == "__main__":
    main()
