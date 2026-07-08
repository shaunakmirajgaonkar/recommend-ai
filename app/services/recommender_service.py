"""
Combines collaborative filtering and content-based scores into a single
hybrid ranking, with human-readable explanations for why each item was
recommended (essential for user trust and for the explainability
requirement). Also handles Redis caching of results per user.

The actual ranking computation lives in app/ml/hybrid_ranking.py and is
shared with training_service.py's drift-baseline capture, so live serving
and the baseline can never diverge in how items are selected.
"""
import logging
from typing import List, Dict, Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.models import Interaction, Item, User
from app.services.model_registry import registry
from app.cache import get_cached_recommendations, set_cached_recommendations
from app.ab_group import compute_ab_group
from app.ml.hybrid_ranking import rank_hybrid

logger = logging.getLogger("recommendai.recommender")


def _get_user_rated_items(db: Session, user_id: str) -> List[str]:
    rows = db.query(Interaction.item_id).filter(
        Interaction.user_id == user_id, Interaction.interaction_type == "rating"
    ).all()
    return [r[0] for r in rows]


def _get_all_interacted_items(db: Session, user_id: str) -> set:
    rows = db.query(Interaction.item_id).filter(Interaction.user_id == user_id).all()
    return {r[0] for r in rows}


def assign_ab_group(user_id: str) -> str:
    """Thin wrapper kept for backward compatibility within this module -
    delegates to the shared utility so seed-time and request-time
    assignment can never drift apart again."""
    return compute_ab_group(user_id)


def _build_explanation(strategy: str, cf_component: float, cb_component: float,
                        similar_rated_item_title: Optional[str], similar_content_title: Optional[str]) -> str:
    parts = []
    if strategy in ("collaborative", "hybrid") and similar_rated_item_title:
        parts.append(f"users with similar taste to you also rated \"{similar_rated_item_title}\" highly")
    if strategy in ("content", "hybrid") and similar_content_title:
        parts.append(f"it's similar in content to \"{similar_content_title}\", which you've engaged with")
    if not parts:
        return "Recommended based on overall popularity and your activity patterns."
    return "Recommended because " + " and ".join(parts) + "."


def get_recommendations(db: Session, user_external_ref: str, top_k: int = None,
                         strategy: str = "hybrid", use_cache: bool = True) -> Dict:
    top_k = top_k or settings.TOP_K_DEFAULT

    user = db.query(User).filter(User.external_ref == user_external_ref).first()
    if not user:
        return {"error": f"Unknown user '{user_external_ref}'. Seed data first or create this user."}

    if not registry.is_ready():
        return {"error": "Models not trained yet. Call POST /api/train first."}

    ab_group = assign_ab_group(user.id)

    if use_cache:
        cached = get_cached_recommendations(user.id)
        if cached:
            cached["from_cache"] = True
            return cached

    excluded = _get_all_interacted_items(db, user.id)
    rated_items = _get_user_rated_items(db, user.id)

    if ab_group == "treatment":
        cf_weight, cb_weight = 0.4, 0.6
    else:
        cf_weight, cb_weight = settings.HYBRID_CF_WEIGHT, settings.HYBRID_CB_WEIGHT

    ranked, cf_norm, cb_norm = rank_hybrid(
        registry.cf_model, registry.cb_model, user.id, rated_items, excluded,
        top_k, cf_weight, cb_weight, strategy=strategy,
    )

    if not ranked:
        return {"error": "No candidates available - not enough data for this user yet.", "ab_group": ab_group}

    items_by_id = {i.id: i for i in db.query(Item).filter(Item.id.in_([r[0] for r in ranked])).all()}

    results = []
    for item_id, score in ranked:
        item = items_by_id.get(item_id)
        if not item:
            continue

        similar_rated = registry.cf_model.most_similar_rated_item(user.id, item_id, rated_items) if rated_items else None
        similar_rated_title = items_by_id.get(similar_rated).title if similar_rated and similar_rated in items_by_id else \
            (db.query(Item).filter(Item.id == similar_rated).first().title if similar_rated else None)

        content_neighbors = registry.cb_model.similar_items(item_id, top_k=1)
        similar_content_title = None
        if content_neighbors and content_neighbors[0][0] in rated_items:
            neighbor_item = db.query(Item).filter(Item.id == content_neighbors[0][0]).first()
            similar_content_title = neighbor_item.title if neighbor_item else None

        explanation = _build_explanation(
            strategy, cf_norm.get(item_id, 0), cb_norm.get(item_id, 0),
            similar_rated_title, similar_content_title,
        )

        results.append({
            "item_id": item.external_ref,
            "title": item.title,
            "category": item.category,
            "tags": item.tags,
            "score": round(score, 4),
            "raw_cf_score": round(registry.cf_model.predict_score(user.id, item_id), 4),
            "explanation": explanation,
        })

    response = {
        "user_id": user_external_ref,
        "ab_group": ab_group,
        "strategy": strategy,
        "recommendations": results,
        "from_cache": False,
    }

    if use_cache:
        set_cached_recommendations(user.id, response)

    return response
