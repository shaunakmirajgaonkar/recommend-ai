"""
A/B test outcome analysis: compares click-through rate between the
"control" (default hybrid weights) and "treatment" (content-weighted hybrid)
groups, based on ServedRecommendation records logged by recommender_service
and interaction_service.
"""
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.models import ServedRecommendation


def get_ab_test_results(db: Session) -> dict:
    results = {}
    for group in ("control", "treatment"):
        total = db.query(func.count(ServedRecommendation.id)).filter(
            ServedRecommendation.ab_group == group
        ).scalar() or 0
        clicked = db.query(func.count(ServedRecommendation.id)).filter(
            ServedRecommendation.ab_group == group, ServedRecommendation.was_clicked == True  # noqa: E712
        ).scalar() or 0

        ctr = (clicked / total) if total > 0 else 0.0
        results[group] = {
            "total_served": total,
            "total_clicked": clicked,
            "click_through_rate": round(ctr, 4),
        }

    control_ctr = results["control"]["click_through_rate"]
    treatment_ctr = results["treatment"]["click_through_rate"]
    lift = ((treatment_ctr - control_ctr) / control_ctr * 100) if control_ctr > 0 else None

    return {
        "control": results["control"],
        "treatment": results["treatment"],
        "treatment_lift_pct": round(lift, 2) if lift is not None else None,
        "note": "control = standard hybrid weights (60% CF / 40% content). "
                "treatment = content-weighted hybrid (40% CF / 60% content).",
    }
