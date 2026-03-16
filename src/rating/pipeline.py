"""Rate news articles using the best trained model."""

import logging

from tqdm import tqdm

from src.data.database import Database, Rating
from src.models.base import BaseClassifier

logger = logging.getLogger(__name__)


def rate_articles(
    model: BaseClassifier,
    db: Database,
    confidence_threshold: float = 0.7,
    batch_size: int = 32,
) -> dict:
    """Rate all unrated articles in the database using the given model.

    Returns summary stats.
    """
    articles = db.get_unrated_articles()
    if not articles:
        logger.info("No unrated articles found")
        return {"total": 0, "rated": 0, "skipped_low_confidence": 0}

    logger.info(f"Rating {len(articles)} articles with {model.name}")

    texts = []
    article_ids = []
    for article in articles:
        text = f"{article.headline}\n{article.body or ''}"
        texts.append(text)
        article_ids.append(article.id)

    # Predict in batches
    all_predictions = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Rating articles"):
        batch = texts[i : i + batch_size]
        preds = model.predict(batch)
        all_predictions.extend(preds)

    # Update database
    rated = 0
    skipped = 0
    for article_id, pred in zip(article_ids, all_predictions):
        label = pred["label"]
        confidence = pred["confidence"]

        if confidence < confidence_threshold:
            skipped += 1
            continue

        # Map binary labels to Rating enum
        binary_map = {"reliable": Rating.TRUE, "unreliable": Rating.FALSE}
        try:
            rating = binary_map.get(label) or Rating(label)
        except ValueError:
            logger.warning(f"Unknown rating '{label}' for article {article_id}")
            skipped += 1
            continue

        db.update_article_rating(article_id, rating, confidence, model.name)
        rated += 1

    stats = {
        "total": len(articles),
        "rated": rated,
        "skipped_low_confidence": skipped,
        "model": model.name,
        "confidence_threshold": confidence_threshold,
    }
    logger.info(f"Rating complete: {rated}/{len(articles)} rated, {skipped} skipped (low confidence)")
    return stats
