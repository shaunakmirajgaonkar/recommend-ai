"""
Collaborative filtering via matrix factorization (Truncated SVD over the
sparse user-item interaction matrix). Learns latent user/item factors purely
from interaction patterns - no item metadata needed. This is what actually
detects "users who behave like you also liked X."
"""
import logging
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

logger = logging.getLogger("recommendai.cf")


class CollaborativeFilteringModel:
    def __init__(self, n_factors: int = 20):
        self.n_factors = n_factors
        self.model: TruncatedSVD = None
        self.user_factors: np.ndarray = None
        self.item_factors: np.ndarray = None
        self.user_id_to_idx: Dict[str, int] = {}
        self.item_id_to_idx: Dict[str, int] = {}
        self.idx_to_item_id: Dict[int, str] = {}
        self.global_mean: float = 3.0
        self.is_trained = False

    def fit(self, interactions: List[Tuple[str, str, float]]) -> dict:
        """interactions: list of (user_id, item_id, rating) tuples."""
        user_ids = sorted({u for u, _, _ in interactions})
        item_ids = sorted({i for _, i, _ in interactions})

        self.user_id_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
        self.item_id_to_idx = {iid: idx for idx, iid in enumerate(item_ids)}
        self.idx_to_item_id = {idx: iid for iid, idx in self.item_id_to_idx.items()}

        ratings = [r for _, _, r in interactions]
        self.global_mean = float(np.mean(ratings)) if ratings else 3.0

        rows = [self.user_id_to_idx[u] for u, _, _ in interactions]
        cols = [self.item_id_to_idx[i] for _, i, _ in interactions]
        vals = [r - self.global_mean for _, _, r in interactions]  # mean-centered

        n_users, n_items = len(user_ids), len(item_ids)
        matrix = csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))

        effective_factors = min(self.n_factors, min(n_users, n_items) - 1, 50)
        effective_factors = max(effective_factors, 2)

        self.model = TruncatedSVD(n_components=effective_factors, random_state=42)
        self.user_factors = self.model.fit_transform(matrix)
        self.item_factors = self.model.components_.T

        self.is_trained = True
        logger.info(f"CF model trained: {n_users} users, {n_items} items, {effective_factors} factors")

        return {"n_users": n_users, "n_items": n_items, "n_factors": effective_factors}

    def predict_score(self, user_id: str, item_id: str) -> float:
        if not self.is_trained or user_id not in self.user_id_to_idx or item_id not in self.item_id_to_idx:
            return self.global_mean

        u_idx = self.user_id_to_idx[user_id]
        i_idx = self.item_id_to_idx[item_id]
        score = float(np.dot(self.user_factors[u_idx], self.item_factors[i_idx])) + self.global_mean
        return max(1.0, min(5.0, score))

    def recommend_for_user(self, user_id: str, top_k: int = 10, exclude_items: set = None) -> List[Tuple[str, float]]:
        if not self.is_trained or user_id not in self.user_id_to_idx:
            return []

        exclude_items = exclude_items or set()
        u_idx = self.user_id_to_idx[user_id]
        scores = self.item_factors @ self.user_factors[u_idx] + self.global_mean

        ranked = sorted(
            ((self.idx_to_item_id[idx], float(score)) for idx, score in enumerate(scores)
             if self.idx_to_item_id[idx] not in exclude_items),
            key=lambda x: x[1], reverse=True,
        )
        return ranked[:top_k]

    def most_similar_rated_item(self, user_id: str, candidate_item_id: str, rated_items: List[str]) -> str:
        """Used for explainability: find which of the user's previously-rated
        items is most similar (in latent space) to the recommended item."""
        if not self.is_trained or candidate_item_id not in self.item_id_to_idx:
            return None
        candidate_vec = self.item_factors[self.item_id_to_idx[candidate_item_id]]

        best_item, best_sim = None, -1
        for rated in rated_items:
            if rated not in self.item_id_to_idx:
                continue
            rated_vec = self.item_factors[self.item_id_to_idx[rated]]
            denom = (np.linalg.norm(candidate_vec) * np.linalg.norm(rated_vec))
            sim = float(np.dot(candidate_vec, rated_vec) / denom) if denom > 0 else 0
            if sim > best_sim:
                best_sim, best_item = sim, rated
        return best_item
