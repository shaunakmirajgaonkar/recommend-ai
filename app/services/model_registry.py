"""
In-process registry holding the currently-trained CF and content-based
models as singletons, so training happens once (via /train endpoint) and
every subsequent recommendation request reuses the trained models instead
of retraining per-request. Also tracks the baseline score distribution from
training time, used later for drift detection.
"""
import logging
from typing import Optional, List

import numpy as np

from app.ml.matrix_factorization import CollaborativeFilteringModel
from app.ml.content_based import ContentBasedModel
from app.config import settings

logger = logging.getLogger("recommendai.registry")


class ModelRegistry:
    def __init__(self):
        self.cf_model: Optional[CollaborativeFilteringModel] = None
        self.cb_model: Optional[ContentBasedModel] = None
        self.baseline_score_distribution: Optional[List[float]] = None

    def is_ready(self) -> bool:
        return self.cf_model is not None and self.cf_model.is_trained and \
               self.cb_model is not None and self.cb_model.is_trained

    def set_models(self, cf_model: CollaborativeFilteringModel, cb_model: ContentBasedModel,
                   baseline_scores: List[float]):
        self.cf_model = cf_model
        self.cb_model = cb_model
        self.baseline_score_distribution = baseline_scores
        logger.info("Model registry updated with newly trained CF and CB models")


registry = ModelRegistry()
