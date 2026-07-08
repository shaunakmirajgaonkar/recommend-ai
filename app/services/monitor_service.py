"""
Model monitoring: detects prediction score drift by comparing the current
window of served recommendation scores against the baseline distribution
captured at training time, using the Kolmogorov-Smirnov two-sample test -
the same statistically-grounded approach used for drift detection in
production ML systems (flags when live behavior has diverged enough from
training-time assumptions to warrant retraining).
"""
import logging
from typing import List

from scipy import stats
from sqlalchemy.orm import Session

from app.config import settings
from app.models import ServedRecommendation, DriftCheck
from app.services.model_registry import registry

logger = logging.getLogger("recommendai.monitor")


def check_for_drift(db: Session, recent_sample_size: int = 200) -> dict:
    if registry.baseline_score_distribution is None:
        return {"checked": False, "reason": "No baseline distribution yet - train the models first."}

    recent_scores = [
        r.raw_cf_score for r in db.query(ServedRecommendation)
        .filter(ServedRecommendation.raw_cf_score.isnot(None))
        .order_by(ServedRecommendation.served_at.desc())
        .limit(recent_sample_size).all()
    ]

    if len(recent_scores) < 30:
        return {"checked": False, "reason": f"Not enough served recommendations yet ({len(recent_scores)}/30 minimum)."}

    ks_stat, p_value = stats.ks_2samp(registry.baseline_score_distribution, recent_scores)
    is_drifted = bool(ks_stat > settings.DRIFT_KS_THRESHOLD)

    drift_check = DriftCheck(
        ks_statistic=float(ks_stat), p_value=float(p_value),
        is_drifted=is_drifted, sample_size=len(recent_scores),
    )
    db.add(drift_check)
    db.commit()

    return {
        "checked": True,
        "ks_statistic": round(float(ks_stat), 4),
        "p_value": round(float(p_value), 4),
        "is_drifted": is_drifted,
        "threshold": settings.DRIFT_KS_THRESHOLD,
        "sample_size": len(recent_scores),
        "recommendation": (
            "Score distribution has drifted beyond threshold - consider retraining."
            if is_drifted else "No significant drift detected - model is still representative."
        ),
    }


def get_drift_history(db: Session, limit: int = 20) -> List[dict]:
    checks = db.query(DriftCheck).order_by(DriftCheck.checked_at.desc()).limit(limit).all()
    return [
        {
            "ks_statistic": c.ks_statistic, "p_value": c.p_value,
            "is_drifted": c.is_drifted, "sample_size": c.sample_size,
            "checked_at": c.checked_at.isoformat(),
        }
        for c in checks
    ]
