"""Tests for model interfaces."""

import pytest
import tempfile
from pathlib import Path

from src.models.tfidf_models import TfidfClassifier
from src.models.ensemble import EnsembleClassifier


# Simple training data
TRAIN_TEXTS = [
    "The earth is round and orbits the sun",
    "Scientists confirm gravity exists",
    "Water is made of hydrogen and oxygen",
    "Vaccines are safe and effective",
    "The moon landing was real",
    "5G towers cause brain damage",
    "Drinking bleach cures diseases",
    "The earth is flat and space is fake",
    "Chemtrails control the population",
    "Birds are government surveillance drones",
] * 5  # Repeat for minimum training size

TRAIN_LABELS = [
    "true", "true", "true", "true", "true",
    "false", "false", "false", "false", "false",
] * 5


class TestTfidfClassifier:
    def test_train_and_predict(self):
        model = TfidfClassifier(classifier_type="logistic_regression", max_features=1000)
        model.train(TRAIN_TEXTS, TRAIN_LABELS)
        preds = model.predict(["The earth orbits the sun"])
        assert len(preds) == 1
        assert "label" in preds[0]
        assert "confidence" in preds[0]
        assert preds[0]["label"] in ("true", "false")
        assert 0 <= preds[0]["confidence"] <= 1

    def test_predict_batch(self):
        model = TfidfClassifier(classifier_type="logistic_regression", max_features=1000)
        model.train(TRAIN_TEXTS, TRAIN_LABELS)
        preds = model.predict(["text one", "text two", "text three"])
        assert len(preds) == 3

    def test_save_and_load(self):
        model = TfidfClassifier(classifier_type="logistic_regression", max_features=1000)
        model.train(TRAIN_TEXTS, TRAIN_LABELS)
        original_preds = model.predict(["The sun is hot"])

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)
            loaded = TfidfClassifier(classifier_type="logistic_regression", max_features=1000)
            loaded.load(tmpdir)
            loaded_preds = loaded.predict(["The sun is hot"])

        assert original_preds[0]["label"] == loaded_preds[0]["label"]

    def test_predict_without_training_raises(self):
        model = TfidfClassifier()
        with pytest.raises(RuntimeError):
            model.predict(["some text"])

    def test_all_classifier_types(self):
        for clf_type in ["logistic_regression", "svm", "random_forest", "xgboost"]:
            model = TfidfClassifier(classifier_type=clf_type, max_features=1000)
            model.train(TRAIN_TEXTS, TRAIN_LABELS)
            preds = model.predict(["test text"])
            assert preds[0]["label"] in ("true", "false")

    def test_invalid_classifier_raises(self):
        with pytest.raises(ValueError):
            TfidfClassifier(classifier_type="nonexistent")


class TestEnsemble:
    def test_ensemble_predict(self):
        m1 = TfidfClassifier(classifier_type="logistic_regression", max_features=1000)
        m2 = TfidfClassifier(classifier_type="random_forest", max_features=1000)
        m1.train(TRAIN_TEXTS, TRAIN_LABELS)
        m2.train(TRAIN_TEXTS, TRAIN_LABELS)

        ensemble = EnsembleClassifier(models=[m1, m2])
        preds = ensemble.predict(["The earth is round"])
        assert len(preds) == 1
        assert preds[0]["label"] in ("true", "false")

    def test_ensemble_weight_mismatch_raises(self):
        m1 = TfidfClassifier(classifier_type="logistic_regression", max_features=1000)
        with pytest.raises(ValueError):
            EnsembleClassifier(models=[m1], weights=[1.0, 2.0])
