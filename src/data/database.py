"""SQLite database layer using SQLAlchemy ORM."""

from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, Column, Integer, String, Text, Float, DateTime, Enum
from sqlalchemy.orm import declarative_base, sessionmaker
import enum

Base = declarative_base()


class Rating(enum.Enum):
    TRUE = "true"
    MOSTLY_TRUE = "mostly_true"
    MIXED = "mixed"
    MOSTLY_FALSE = "mostly_false"
    FALSE = "false"


class FactCheck(Base):
    __tablename__ = "fact_checks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source = Column(String(50), nullable=False, index=True)  # snopes, politifact, fullfact, liar, isot
    claim_text = Column(Text, nullable=False)
    article_text = Column(Text)
    original_rating = Column(String(100), nullable=False)
    normalized_rating = Column(Enum(Rating), nullable=False, index=True)
    url = Column(String(500), unique=True)
    date_published = Column(DateTime)
    date_scraped = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<FactCheck(source={self.source}, rating={self.normalized_rating})>"


class NewsArticle(Base):
    __tablename__ = "news_articles"

    id = Column(Integer, primary_key=True, autoincrement=True)
    outlet = Column(String(50), nullable=False, index=True)
    headline = Column(Text, nullable=False)
    body = Column(Text)
    url = Column(String(500), unique=True)
    author = Column(String(200))
    date_published = Column(DateTime)
    date_scraped = Column(DateTime, default=datetime.utcnow)
    predicted_rating = Column(Enum(Rating))
    confidence = Column(Float)
    model_used = Column(String(100))

    def __repr__(self):
        return f"<NewsArticle(outlet={self.outlet}, headline={self.headline[:50]})>"


class Database:
    """Manage database connections and operations."""

    def __init__(self, db_path: str = "data/fake_news.db"):
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}", echo=False)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)

    def get_session(self):
        return self.Session()

    def add_fact_check(self, **kwargs) -> FactCheck:
        session = self.get_session()
        try:
            # Skip if URL already exists
            if kwargs.get("url"):
                existing = session.query(FactCheck).filter_by(url=kwargs["url"]).first()
                if existing:
                    return existing
            fc = FactCheck(**kwargs)
            session.add(fc)
            session.commit()
            session.refresh(fc)
            return fc
        finally:
            session.close()

    def add_fact_checks_bulk(self, records: list[dict]) -> int:
        """Bulk insert fact checks, skipping duplicates by URL. Returns count of inserted."""
        session = self.get_session()
        inserted = 0
        try:
            for rec in records:
                if rec.get("url"):
                    existing = session.query(FactCheck).filter_by(url=rec["url"]).first()
                    if existing:
                        continue
                session.add(FactCheck(**rec))
                inserted += 1
            session.commit()
            return inserted
        finally:
            session.close()

    def add_news_article(self, **kwargs) -> NewsArticle:
        session = self.get_session()
        try:
            if kwargs.get("url"):
                existing = session.query(NewsArticle).filter_by(url=kwargs["url"]).first()
                if existing:
                    return existing
            article = NewsArticle(**kwargs)
            session.add(article)
            session.commit()
            session.refresh(article)
            return article
        finally:
            session.close()

    def get_all_fact_checks(self) -> list[FactCheck]:
        session = self.get_session()
        try:
            return session.query(FactCheck).all()
        finally:
            session.close()

    def get_unrated_articles(self) -> list[NewsArticle]:
        session = self.get_session()
        try:
            return session.query(NewsArticle).filter(NewsArticle.predicted_rating.is_(None)).all()
        finally:
            session.close()

    def update_article_rating(self, article_id: int, rating: Rating, confidence: float, model: str):
        session = self.get_session()
        try:
            article = session.query(NewsArticle).get(article_id)
            if article:
                article.predicted_rating = rating
                article.confidence = confidence
                article.model_used = model
                session.commit()
        finally:
            session.close()

    def get_fact_check_count(self) -> dict[str, int]:
        """Return count of fact checks per source."""
        session = self.get_session()
        try:
            from sqlalchemy import func
            results = (
                session.query(FactCheck.source, func.count(FactCheck.id))
                .group_by(FactCheck.source)
                .all()
            )
            return dict(results)
        finally:
            session.close()

    def get_rating_distribution(self) -> dict[str, int]:
        """Return count per normalized rating."""
        session = self.get_session()
        try:
            from sqlalchemy import func
            results = (
                session.query(FactCheck.normalized_rating, func.count(FactCheck.id))
                .group_by(FactCheck.normalized_rating)
                .all()
            )
            return {r.value if hasattr(r, "value") else str(r): c for r, c in results}
        finally:
            session.close()
