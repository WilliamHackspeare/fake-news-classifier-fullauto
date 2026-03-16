"""Abstract model interface for all classifiers."""

from abc import ABC, abstractmethod
from pathlib import Path


class BaseClassifier(ABC):
    """Abstract base class for fake news classifiers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short name for this model (e.g., 'tfidf_logreg', 'roberta')."""
        ...

    @abstractmethod
    def train(self, texts: list[str], labels: list[str], val_texts: list[str] = None, val_labels: list[str] = None):
        """Train the model on labeled data."""
        ...

    @abstractmethod
    def predict(self, texts: list[str]) -> list[dict]:
        """Predict labels for texts. Returns list of {label: str, confidence: float}."""
        ...

    @abstractmethod
    def save(self, path: str):
        """Save model artifacts to disk."""
        ...

    @abstractmethod
    def load(self, path: str):
        """Load model artifacts from disk."""
        ...

    def predict_single(self, text: str) -> dict:
        """Convenience method for single predictions."""
        return self.predict([text])[0]
