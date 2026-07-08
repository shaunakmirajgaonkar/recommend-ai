"""
Shared hybrid ranking logic. Previously this logic was duplicated: once in
recommender_service.py for live serving, and approximated differently (or
not at all) for the training-time drift baseline - causing the baseline and
live samples to be selected via genuinely different methods (pure CF top-K
vs CF+content-based hybrid top-K), which showed up as elevated "drift" that
had nothing to do with actual model drift. This module is the single source
of truth for hybrid ranking, used identically by both call sites so they can
never diverge again.
"""
from typing import Dict, List, Tuple


def normalize_scores(d: dict) -> dict:
    if not d:
        return {}
    vals = list(d.values())
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return {k: (v - lo) / span for k, v in d.items()}


def rank_hybrid(
    cf_model, cb_model, user_id: str, rated_items: List[str], excluded_items: set,
    top_k: int, cf_weight: float, cb_weight: float, strategy: str = "hybrid",
) -> Tuple[List[Tuple[str, float]], Dict[str, float], Dict[str, float]]:
    """Returns (ranked [(item_id, hybrid_score), ...], cf_norm dict, cb_norm dict)
    - the exact same ranking computation used for live recommendations, so it
    can also be used to build a genuinely comparable training-time baseline."""
    cf_recs = dict(cf_model.recommend_for_user(user_id, top_k=top_k * 3, exclude_items=excluded_items))
    cb_recs = dict(cb_model.recommend_from_history(rated_items, top_k=top_k * 3, exclude_items=excluded_items))

    all_candidate_ids = set(cf_recs.keys()) | set(cb_recs.keys())
    if not all_candidate_ids:
        return [], {}, {}

    cf_norm = normalize_scores(cf_recs)
    cb_norm = normalize_scores(cb_recs)

    hybrid_scores = {}
    for item_id in all_candidate_ids:
        cf_component = cf_norm.get(item_id, 0.0)
        cb_component = cb_norm.get(item_id, 0.0)
        if strategy == "collaborative":
            hybrid_scores[item_id] = cf_component
        elif strategy == "content":
            hybrid_scores[item_id] = cb_component
        else:
            hybrid_scores[item_id] = cf_weight * cf_component + cb_weight * cb_component

    ranked = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return ranked, cf_norm, cb_norm
