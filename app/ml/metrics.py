"""
Standard recommendation quality metrics: RMSE (rating prediction accuracy),
Precision@K and Recall@K (ranking quality) - computed on a held-out test
split so training metrics reflect genuine generalization, not memorization.
"""
from typing import List, Tuple, Dict
import numpy as np


def rmse(predictions: List[float], actuals: List[float]) -> float:
    if not predictions:
        return 0.0
    preds, acts = np.array(predictions), np.array(actuals)
    return float(np.sqrt(np.mean((preds - acts) ** 2)))


def precision_recall_at_k(
    recommended_items: List[str], relevant_items: set, k: int = 10
) -> Tuple[float, float]:
    """relevant_items = items the user actually rated highly (>=4) in the
    held-out test set. Precision@K = fraction of the top-K recommendations
    that were relevant. Recall@K = fraction of all relevant items captured
    in the top-K."""
    top_k = recommended_items[:k]
    if not top_k:
        return 0.0, 0.0

    hits = len(set(top_k) & relevant_items)
    precision = hits / len(top_k)
    recall = hits / len(relevant_items) if relevant_items else 0.0
    return precision, recall


def evaluate_model(
    test_interactions: List[Tuple[str, str, float]],
    recommend_fn,
    k: int = 10,
    relevance_threshold: float = 4.0,
) -> Dict[str, float]:
    """
    test_interactions: held-out (user_id, item_id, rating) tuples.
    recommend_fn: callable(user_id, top_k) -> list of item_ids, used to
                  generate a ranked list per user for precision/recall.
    """
    from collections import defaultdict

    user_relevant = defaultdict(set)
    user_actuals = defaultdict(list)
    for user_id, item_id, rating in test_interactions:
        user_actuals[user_id].append((item_id, rating))
        if rating >= relevance_threshold:
            user_relevant[user_id].add(item_id)

    precisions, recalls = [], []
    for user_id, relevant in user_relevant.items():
        if not relevant:
            continue
        recommended = recommend_fn(user_id, k)
        p, r = precision_recall_at_k(recommended, relevant, k)
        precisions.append(p)
        recalls.append(r)

    return {
        "precision_at_k": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "num_users_evaluated": len(precisions),
    }
