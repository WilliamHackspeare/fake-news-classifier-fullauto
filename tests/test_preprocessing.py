"""Tests for data preprocessing."""

import pytest
import pandas as pd

from src.data.preprocess import basic_clean, clean_for_tfidf, clean_html, normalize_unicode
from src.data.normalize import collapse_to_binary
from src.data.database import Rating
from src.data.splits import create_splits


class TestTextCleaning:
    def test_html_removal(self):
        assert clean_html("<p>Hello <b>world</b></p>") == " Hello  world  "

    def test_html_entities(self):
        assert "'" in clean_html("it&#39;s")

    def test_unicode_normalization(self):
        result = normalize_unicode("caf\u00e9")
        assert "e" in result

    def test_basic_clean_strips(self):
        result = basic_clean("  hello   world  ")
        assert result == "hello world"

    def test_tfidf_lowercase(self):
        result = clean_for_tfidf("Hello WORLD")
        assert result == "hello world"

    def test_tfidf_removes_urls(self):
        result = clean_for_tfidf("Check https://example.com for details")
        assert "https" not in result
        assert "example.com" not in result

    def test_tfidf_removes_emails(self):
        result = clean_for_tfidf("Contact user@example.com for info")
        assert "@" not in result

    def test_empty_string(self):
        assert basic_clean("") == ""
        assert clean_for_tfidf("") == ""


class TestRatingNormalization:
    def test_true_is_reliable(self):
        assert collapse_to_binary(Rating.TRUE) == "reliable"

    def test_mostly_true_is_reliable(self):
        assert collapse_to_binary(Rating.MOSTLY_TRUE) == "reliable"

    def test_false_is_unreliable(self):
        assert collapse_to_binary(Rating.FALSE) == "unreliable"

    def test_mostly_false_is_unreliable(self):
        assert collapse_to_binary(Rating.MOSTLY_FALSE) == "unreliable"

    def test_mixed_is_unreliable(self):
        assert collapse_to_binary(Rating.MIXED) == "unreliable"


class TestSplits:
    def test_basic_split(self):
        df = pd.DataFrame({
            "text": [f"text {i}" for i in range(100)],
            "label": ["true"] * 30 + ["false"] * 30 + ["mixed"] * 40,
            "source": ["test"] * 100,
        })
        train, val, test = create_splits(df, test_size=0.2, val_size=0.2)
        assert len(train) + len(val) + len(test) == 100
        assert len(test) == pytest.approx(20, abs=3)
        assert len(val) == pytest.approx(20, abs=3)

    def test_preserves_columns(self):
        df = pd.DataFrame({
            "text": ["a", "b", "c", "d", "e", "f"] * 10,
            "label": ["true", "false"] * 30,
            "source": ["test"] * 60,
            "extra": [1] * 60,
        })
        train, val, test = create_splits(df)
        assert "extra" in train.columns
        assert "text" in test.columns
