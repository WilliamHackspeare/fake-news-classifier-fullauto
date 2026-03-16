"""Text preprocessing for different model types."""

import html
import re
import unicodedata

import pandas as pd

from src.data.database import Database, FactCheck


def clean_html(text: str) -> str:
    """Remove HTML tags and decode entities."""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return text


def normalize_unicode(text: str) -> str:
    """Normalize unicode characters."""
    return unicodedata.normalize("NFKD", text)


def clean_whitespace(text: str) -> str:
    """Collapse multiple whitespace into single spaces."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def basic_clean(text: str) -> str:
    """Basic cleaning suitable for all models."""
    if not text:
        return ""
    text = clean_html(text)
    text = normalize_unicode(text)
    text = clean_whitespace(text)
    return text


def clean_for_tfidf(text: str) -> str:
    """Additional cleaning for TF-IDF models: lowercase, remove URLs, emails."""
    text = basic_clean(text)
    text = text.lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r"[^\w\s.,!?;:'\"-]", "", text)
    return clean_whitespace(text)


def prepare_dataset(db: Database, for_model: str = "tfidf") -> pd.DataFrame:
    """Load all fact checks from DB and prepare as a DataFrame.

    Args:
        db: Database instance
        for_model: "tfidf" (aggressive cleaning) or "transformer" (minimal cleaning)

    Returns:
        DataFrame with columns: text, label, source, binary_label
    """
    session = db.get_session()
    try:
        fact_checks = session.query(FactCheck).all()

        records = []
        for fc in fact_checks:
            # Combine claim and article text
            parts = []
            if fc.claim_text:
                parts.append(fc.claim_text)
            if fc.article_text:
                parts.append(fc.article_text)
            raw_text = " ".join(parts)

            if for_model == "tfidf":
                text = clean_for_tfidf(raw_text)
            else:
                text = basic_clean(raw_text)

            if not text:
                continue

            label = fc.normalized_rating.value
            binary = "reliable" if label in ("true", "mostly_true") else "unreliable"

            records.append({
                "text": text,
                "label": label,
                "binary_label": binary,
                "source": fc.source,
            })

        return pd.DataFrame(records)
    finally:
        session.close()
