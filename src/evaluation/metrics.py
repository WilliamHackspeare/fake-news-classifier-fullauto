"""Evaluation metrics for classification models."""

import logging

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger(__name__)


def compute_all_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    """Compute all classification metrics.

    Returns dict with accuracy, f1_macro, f1_weighted, precision_macro,
    recall_macro, per_class metrics, and confusion matrix.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

    # Per-class report
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    metrics["per_class"] = {
        label: {
            "precision": vals["precision"],
            "recall": vals["recall"],
            "f1": vals["f1-score"],
            "support": vals["support"],
        }
        for label, vals in report.items()
        if label not in ("accuracy", "macro avg", "weighted avg")
    }

    # Confusion matrix
    labels = sorted(set(y_true) | set(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics["confusion_matrix"] = {
        "labels": labels,
        "matrix": cm.tolist(),
    }

    return metrics


def print_metrics(metrics: dict, model_name: str = ""):
    """Pretty-print metrics to console."""
    header = f"=== {model_name} ===" if model_name else "=== Metrics ==="
    print(f"\n{header}")
    print(f"Accuracy:        {metrics['accuracy']:.4f}")
    print(f"F1 (macro):      {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted):   {metrics['f1_weighted']:.4f}")
    print(f"Precision:       {metrics['precision_macro']:.4f}")
    print(f"Recall:          {metrics['recall_macro']:.4f}")

    print("\nPer-class performance:")
    print(f"  {'Class':<15} {'Precision':>9} {'Recall':>9} {'F1':>9} {'Support':>9}")
    for label, vals in metrics["per_class"].items():
        print(
            f"  {label:<15} {vals['precision']:>9.4f} {vals['recall']:>9.4f} "
            f"{vals['f1']:>9.4f} {vals['support']:>9}"
        )

    print("\nConfusion Matrix:")
    labels = metrics["confusion_matrix"]["labels"]
    matrix = metrics["confusion_matrix"]["matrix"]
    header_row = "  " + " ".join(f"{l[:8]:>8}" for l in labels)
    print(f"  {'Predicted ->':>12}{header_row}")
    for i, row in enumerate(matrix):
        row_str = " ".join(f"{v:>8}" for v in row)
        print(f"  {labels[i][:12]:<12} {row_str}")
