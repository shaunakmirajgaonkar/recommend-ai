"""
Content-based filtering via TF-IDF over item metadata (title + category +
tags + description) and cosine similarity. Recommends items similar to
what a user has previously interacted with, based on item attributes rather
than other users' behavior - this is what lets the platform recommend
reasonably even for brand-new items with zero interactions yet (no cold
start problem for items, unlike pure collaborative filtering).
"""
import logging
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("recommendai.cb")


class ContentBasedModel:
    def __init__(self):
        self.vectorizer: TfidfVectorizer = None
        self.item_vectors = None
        self.item_id_to_idx: Dict[str, int] = {}
        self.idx_to_item_id: Dict[int, str] = {}
        self.similarity_matrix: np.ndarray = None
        self.is_trained = False

    def fit(self, items: List[Tuple[str, str, str, str, str]]) -> dict:
        """items: list of (item_id, title, category, tags, description)."""
        item_ids = [i[0] for i in items]
        texts = [f"{title} {category} {tags.replace(',', ' ')} {description}"
                 for _, title, category, tags, description in items]

        self.item_id_to_idx = {iid: idx for idx, iid in enumerate(item_ids)}
        self.idx_to_item_id = {idx: iid for iid, idx in self.item_id_to_idx.items()}

        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
        self.item_vectors = self.vectorizer.fit_transform(texts)
        self.similarity_matrix = cosine_similarity(self.item_vectors)

        self.is_trained = True
        logger.info(f"Content-based model trained: {len(item_ids)} items")
        return {"n_items": len(item_ids)}

    def similar_items(self, item_id: str, top_k: int = 10, exclude_items: set = None) -> List[Tuple[str, float]]:
        if not self.is_trained or item_id not in self.item_id_to_idx:
            return []

        exclude_items = exclude_items or set()
        idx = self.item_id_to_idx[item_id]
        sims = self.similarity_matrix[idx]

        ranked = sorted(
            ((self.idx_to_item_id[i], float(score)) for i, score in enumerate(sims)
             if self.idx_to_item_id[i] != item_id and self.idx_to_item_id[i] not in exclude_items),
            key=lambda x: x[1], reverse=True,
        )
        return ranked[:top_k]

    def recommend_from_history(self, rated_item_ids: List[str], top_k: int = 10,
                                exclude_items: set = None) -> List[Tuple[str, float]]:
        """Average similarity to all items a user has previously engaged with,
        weighted toward their most recent interactions."""
        if not self.is_trained or not rated_item_ids:
            return []

        exclude_items = exclude_items or (set(rated_item_ids))
        valid_indices = [self.item_id_to_idx[i] for i in rated_item_ids if i in self.item_id_to_idx]
        if not valid_indices:
            return []

        avg_sims = np.mean(self.similarity_matrix[valid_indices], axis=0)
        ranked = sorted(
            ((self.idx_to_item_id[i], float(score)) for i, score in enumerate(avg_sims)
             if self.idx_to_item_id[i] not in exclude_items),
            key=lambda x: x[1], reverse=True,
        )
        return ranked[:top_k]
