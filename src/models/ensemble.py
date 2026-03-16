"""Ensemble classifier combining predictions from multiple models."""

import logging
from collections import Counter

from src.models.base import BaseClassifier

logger = logging.getLogger(__name__)


class EnsembleClassifier(BaseClassifier):
    """Combine predictions from multiple classifiers using majority vote or weighted average."""

    def __init__(self, models: list[BaseClassifier], weights: list[float] | None = None):
        self.models = models
        self.weights = weights or [1.0] * len(models)
        if len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")

    @property
    def name(self) -> str:
        return "ensemble_" + "_".join(m.name for m in self.models)

    def train(self, texts, labels, val_texts=None, val_labels=None):
        """Train all component models."""
        for model in self.models:
            logger.info(f"Training ensemble component: {model.name}")
            model.train(texts, labels, val_texts, val_labels)

    def predict(self, texts: list[str]) -> list[dict]:
        """Predict using weighted majority vote."""
        all_preds = [model.predict(texts) for model in self.models]

        results = []
        for i in range(len(texts)):
            # Weighted vote
            vote_counts: dict[str, float] = {}
            total_conf = 0.0

            for model_idx, preds in enumerate(all_preds):
                label = preds[i]["label"]
                conf = preds[i]["confidence"]
                weight = self.weights[model_idx]
                vote_counts[label] = vote_counts.get(label, 0) + weight * conf
                total_conf += weight * conf

            # Pick the label with highest weighted vote
            best_label = max(vote_counts, key=vote_counts.get)
            best_conf = vote_counts[best_label] / total_conf if total_conf > 0 else 0.5

            results.append({"label": best_label, "confidence": float(best_conf)})

        return results

    def save(self, path: str):
        for model in self.models:
            model.save(path)

    def load(self, path: str):
        for model in self.models:
            model.load(path)
