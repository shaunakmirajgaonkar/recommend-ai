"""
SQLAlchemy ORM models covering the full recommendation lifecycle:
users/items/interactions (the data the models train on), served
recommendations (for explainability/audit), A/B test assignments and
outcomes, and model performance/drift metrics over time.
"""
import datetime
import uuid

from sqlalchemy import Column, String, Integer, Float, Text, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import relationship

from app.database import Base


def gen_id() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=gen_id)
    external_ref = Column(String, unique=True, index=True)  # e.g. "user_042"
    ab_group = Column(String, default="control")  # "control" | "treatment"
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class Item(Base):
    __tablename__ = "items"

    id = Column(String, primary_key=True, default=gen_id)
    external_ref = Column(String, unique=True, index=True)  # e.g. "item_017"
    title = Column(String)
    category = Column(String)  # e.g. "movie", "product", "music", "content"
    tags = Column(Text)  # comma-separated tags used for content-based filtering
    description = Column(Text, default="")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class Interaction(Base):
    __tablename__ = "interactions"

    id = Column(String, primary_key=True, default=gen_id)
    user_id = Column(String, ForeignKey("users.id"), index=True)
    item_id = Column(String, ForeignKey("items.id"), index=True)
    interaction_type = Column(String)  # "view" | "click" | "rating" | "purchase"
    rating = Column(Float, nullable=True)  # 1-5 if interaction_type == "rating", else implicit weight
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User")
    item = relationship("Item")


class ServedRecommendation(Base):
    """Every recommendation actually served, for explainability lookups and
    A/B outcome tracking (did the user click/convert on it afterward?)."""
    __tablename__ = "served_recommendations"

    id = Column(String, primary_key=True, default=gen_id)
    user_id = Column(String, ForeignKey("users.id"), index=True)
    item_id = Column(String, ForeignKey("items.id"), index=True)
    strategy = Column(String)  # "collaborative" | "content" | "hybrid"
    score = Column(Float)  # normalized 0-1 hybrid ranking score, NOT comparable to training-time baseline
    raw_cf_score = Column(Float, nullable=True)  # raw 1-5 scale CF prediction, same units as training baseline - use this for drift detection
    ab_group = Column(String)
    explanation = Column(Text, nullable=True)
    was_clicked = Column(Boolean, default=False)
    served_at = Column(DateTime, default=datetime.datetime.utcnow)


class ModelTrainingRun(Base):
    """One row per training run - mirrors what's also logged to MLflow, kept
    here too so the dashboard can show history without querying MLflow."""
    __tablename__ = "model_training_runs"

    id = Column(String, primary_key=True, default=gen_id)
    model_type = Column(String)  # "collaborative" | "content"
    num_users = Column(Integer)
    num_items = Column(Integer)
    num_interactions = Column(Integer)
    rmse = Column(Float, nullable=True)
    precision_at_k = Column(Float, nullable=True)
    recall_at_k = Column(Float, nullable=True)
    mlflow_run_id = Column(String, nullable=True)
    trained_at = Column(DateTime, default=datetime.datetime.utcnow)


class DriftCheck(Base):
    """Result of comparing current recommendation score distribution against
    the training-time baseline via Kolmogorov-Smirnov test."""
    __tablename__ = "drift_checks"

    id = Column(String, primary_key=True, default=gen_id)
    ks_statistic = Column(Float)
    p_value = Column(Float)
    is_drifted = Column(Boolean)
    sample_size = Column(Integer)
    checked_at = Column(DateTime, default=datetime.datetime.utcnow)
