"""TF-IDF based classifiers: Logistic Regression, SVM, Random Forest, XGBoost."""

import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from src.models.base import BaseClassifier

logger = logging.getLogger(__name__)

CLASSIFIERS = {
    "logistic_regression": lambda: LogisticRegression(
        max_iter=1000, C=1.0, solver="lbfgs"
    ),
    "svm": lambda: CalibratedClassifierCV(LinearSVC(max_iter=2000, C=1.0)),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=None, n_jobs=-1
    ),
    "xgboost": lambda: XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        use_label_encoder=False, eval_metric="mlogloss",
    ),
}


class TfidfClassifier(BaseClassifier):
    """TF-IDF vectorizer + sklearn/xgboost classifier."""

    def __init__(
        self,
        classifier_type: str = "logistic_regression",
        max_features: int = 50000,
        ngram_range: tuple[int, int] = (1, 3),
    ):
        if classifier_type not in CLASSIFIERS:
            raise ValueError(f"Unknown classifier: {classifier_type}. Choose from {list(CLASSIFIERS)}")
        self.classifier_type = classifier_type
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.classifier = CLASSIFIERS[classifier_type]()
        self._label_encoder = LabelEncoder() if classifier_type == "xgboost" else None
        self._is_trained = False

    @property
    def name(self) -> str:
        return f"tfidf_{self.classifier_type}"

    def train(self, texts: list[str], labels: list[str], val_texts=None, val_labels=None):
        logger.info(f"Training {self.name} on {len(texts)} samples")
        X = self.vectorizer.fit_transform(texts)
        y = self._label_encoder.fit_transform(labels) if self._label_encoder else labels
        self.classifier.fit(X, y)
        self._is_trained = True

        if val_texts and val_labels:
            X_val = self.vectorizer.transform(val_texts)
            y_val = self._label_encoder.transform(val_labels) if self._label_encoder else val_labels
            val_score = self.classifier.score(X_val, y_val)
            logger.info(f"Validation accuracy: {val_score:.4f}")

    def predict(self, texts: list[str]) -> list[dict]:
        if not self._is_trained:
            raise RuntimeError("Model not trained. Call train() or load() first.")

        X = self.vectorizer.transform(texts)
        raw_predictions = self.classifier.predict(X)
        predictions = (
            self._label_encoder.inverse_transform(raw_predictions)
            if self._label_encoder
            else raw_predictions
        )

        # Get probabilities if available
        if hasattr(self.classifier, "predict_proba"):
            probas = self.classifier.predict_proba(X)
            confidences = np.max(probas, axis=1)
        else:
            confidences = [1.0] * len(predictions)

        return [
            {"label": pred, "confidence": float(conf)}
            for pred, conf in zip(predictions, confidences)
        ]

    def save(self, path: str):
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        with open(save_path / f"{self.name}_vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)
        with open(save_path / f"{self.name}_classifier.pkl", "wb") as f:
            pickle.dump(self.classifier, f)
        if self._label_encoder:
            with open(save_path / f"{self.name}_label_encoder.pkl", "wb") as f:
                pickle.dump(self._label_encoder, f)
        logger.info(f"Saved {self.name} to {save_path}")

    def load(self, path: str):
        load_path = Path(path)
        with open(load_path / f"{self.name}_vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(load_path / f"{self.name}_classifier.pkl", "rb") as f:
            self.classifier = pickle.load(f)
        le_path = load_path / f"{self.name}_label_encoder.pkl"
        if le_path.exists():
            with open(le_path, "rb") as f:
                self._label_encoder = pickle.load(f)
        self._is_trained = True
        logger.info(f"Loaded {self.name} from {load_path}")


def train_all_tfidf(
    texts: list[str],
    labels: list[str],
    val_texts: list[str] = None,
    val_labels: list[str] = None,
    max_features: int = 50000,
    ngram_range: tuple[int, int] = (1, 3),
) -> list[TfidfClassifier]:
    """Train all TF-IDF model variants and return them."""
    models = []
    for clf_type in CLASSIFIERS:
        model = TfidfClassifier(
            classifier_type=clf_type,
            max_features=max_features,
            ngram_range=ngram_range,
        )
        model.train(texts, labels, val_texts, val_labels)
        models.append(model)
    return models
