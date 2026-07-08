"""
Records user interactions (views, clicks, ratings, purchases). This is the
real-time update mechanism: every new interaction invalidates that user's
cached recommendations (so the next request recomputes fresh ones) and
optionally streams the event to Kafka for downstream consumers.
"""
import datetime
import logging
from typing import Optional

from sqlalchemy.orm import Session

from app.models import User, Item, Interaction, ServedRecommendation
from app.cache import invalidate_user_cache
from app.kafka_producer import publish_interaction_event

logger = logging.getLogger("recommendai.interactions")


def record_interaction(
    db: Session, user_external_ref: str, item_external_ref: str,
    interaction_type: str, rating: Optional[float] = None,
) -> dict:
    user = db.query(User).filter(User.external_ref == user_external_ref).first()
    item = db.query(Item).filter(Item.external_ref == item_external_ref).first()

    if not user or not item:
        return {"recorded": False, "reason": "Unknown user or item external_ref."}

    interaction = Interaction(
        user_id=user.id, item_id=item.id,
        interaction_type=interaction_type, rating=rating,
    )
    db.add(interaction)

    # if this interaction is a click on a previously served recommendation,
    # mark it for A/B outcome tracking
    if interaction_type == "click":
        served = db.query(ServedRecommendation).filter(
            ServedRecommendation.user_id == user.id,
            ServedRecommendation.item_id == item.id,
            ServedRecommendation.was_clicked == False,  # noqa: E712
        ).order_by(ServedRecommendation.served_at.desc()).first()
        if served:
            served.was_clicked = True

    db.commit()

    # real-time cache invalidation - next recommendation request recomputes
    invalidate_user_cache(user.id)

    # optional streaming (no-op if Kafka disabled/unavailable)
    publish_interaction_event({
        "user_id": user_external_ref,
        "item_id": item_external_ref,
        "interaction_type": interaction_type,
        "rating": rating,
        "timestamp": datetime.datetime.utcnow().isoformat(),
    })

    return {"recorded": True}


def log_served_recommendations(db: Session, user_external_ref: str, recommendations: list,
                                strategy: str, ab_group: str) -> None:
    """Persist each served recommendation so click-through can be attributed
    back to it later for A/B outcome analysis."""
    user = db.query(User).filter(User.external_ref == user_external_ref).first()
    if not user:
        return

    for rec in recommendations:
        item = db.query(Item).filter(Item.external_ref == rec["item_id"]).first()
        if not item:
            continue
        db.add(ServedRecommendation(
            user_id=user.id, item_id=item.id, strategy=strategy,
            score=rec["score"], raw_cf_score=rec.get("raw_cf_score"),
            ab_group=ab_group, explanation=rec["explanation"],
        ))
    db.commit()
