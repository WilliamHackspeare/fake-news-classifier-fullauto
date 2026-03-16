"""Model comparison framework."""

import json
import logging
import time
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import compute_all_metrics, print_metrics
from src.models.base import BaseClassifier

logger = logging.getLogger(__name__)


def evaluate_model(
    model: BaseClassifier,
    test_texts: list[str],
    test_labels: list[str],
) -> dict:
    """Evaluate a single model and return metrics + timing."""
    start = time.time()
    predictions = model.predict(test_texts)
    elapsed = time.time() - start

    pred_labels = [p["label"] for p in predictions]
    avg_confidence = sum(p["confidence"] for p in predictions) / len(predictions)

    metrics = compute_all_metrics(test_labels, pred_labels)
    metrics["model_name"] = model.name
    metrics["latency_total_s"] = round(elapsed, 2)
    metrics["latency_per_item_ms"] = round((elapsed / len(test_texts)) * 1000, 2)
    metrics["avg_confidence"] = round(avg_confidence, 4)

    return metrics


def compare_models(
    models: list[BaseClassifier],
    test_texts: list[str],
    test_labels: list[str],
    output_path: str | None = None,
) -> pd.DataFrame:
    """Evaluate all models on the same test set and return comparison table."""
    results = []

    for model in models:
        logger.info(f"Evaluating {model.name}...")
        metrics = evaluate_model(model, test_texts, test_labels)
        print_metrics(metrics, model.name)

        results.append({
            "model": model.name,
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
            "precision": metrics["precision_macro"],
            "recall": metrics["recall_macro"],
            "latency_ms": metrics["latency_per_item_ms"],
            "avg_confidence": metrics["avg_confidence"],
        })

    df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)

    print("\n" + "=" * 80)
    print("MODEL COMPARISON (sorted by F1 macro)")
    print("=" * 80)
    print(df.to_string(index=False, float_format="%.4f"))

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Comparison saved to {path}")

        # Also save full metrics as JSON
        json_path = path.with_suffix(".json")
        # Re-evaluate to get full metrics (including confusion matrices)
        full_results = []
        for model in models:
            m = evaluate_model(model, test_texts, test_labels)
            full_results.append(m)
        with open(json_path, "w") as f:
            json.dump(full_results, f, indent=2, default=str)

    return df


def mcnemars_test(model_a_preds: list[str], model_b_preds: list[str], true_labels: list[str]) -> float:
    """McNemar's test for comparing two classifiers. Returns p-value."""
    from scipy.stats import binom_test

    a_correct = [p == t for p, t in zip(model_a_preds, true_labels)]
    b_correct = [p == t for p, t in zip(model_b_preds, true_labels)]

    # Count discordant pairs
    b_right_a_wrong = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)
    a_right_b_wrong = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)

    n = b_right_a_wrong + a_right_b_wrong
    if n == 0:
        return 1.0  # Models agree on everything

    # Two-sided binomial test
    return binom_test(b_right_a_wrong, n, 0.5)
