"""
Trains the collaborative filtering and content-based models from current
DB interactions/items, evaluates on a held-out split, logs everything to
MLflow (local file-based tracking, no cloud), and stores results in the
model registry + database for the dashboard.
"""
import logging
import random
from collections import defaultdict
from typing import List, Tuple

import mlflow
from sqlalchemy.orm import Session

from app.config import settings
from app.models import User, Item, Interaction, ModelTrainingRun
from app.ml.matrix_factorization import CollaborativeFilteringModel
from app.ml.content_based import ContentBasedModel
from app.ml.metrics import rmse, evaluate_model
from app.ml.hybrid_ranking import rank_hybrid
from app.services.model_registry import registry

logger = logging.getLogger("recommendai.training")

mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
mlflow.set_experiment("recommendai")


def _load_rating_interactions(db: Session) -> List[Tuple[str, str, float]]:
    rows = db.query(Interaction).filter(Interaction.interaction_type == "rating").all()
    return [(r.user_id, r.item_id, r.rating) for r in rows if r.rating is not None]


def _load_items(db: Session) -> List[Tuple[str, str, str, str, str]]:
    items = db.query(Item).all()
    return [(i.id, i.title or "", i.category or "", i.tags or "", i.description or "") for i in items]


def train_models(db: Session, test_split: float = 0.2) -> dict:
    all_ratings = _load_rating_interactions(db)
    items = _load_items(db)

    if len(all_ratings) < 20:
        return {"trained": False, "reason": "Not enough rating interactions to train on. Seed data first."}

    random.shuffle(all_ratings)
    split_idx = int(len(all_ratings) * (1 - test_split))
    train_ratings, test_ratings = all_ratings[:split_idx], all_ratings[split_idx:]

    with mlflow.start_run() as run:
        mlflow.log_param("n_factors", settings.CF_LATENT_FACTORS)
        mlflow.log_param("train_size", len(train_ratings))
        mlflow.log_param("test_size", len(test_ratings))

        cf_model = CollaborativeFilteringModel(n_factors=settings.CF_LATENT_FACTORS)
        cf_info = cf_model.fit(train_ratings)

        preds = [cf_model.predict_score(u, i) for u, i, _ in test_ratings]
        actuals = [r for _, _, r in test_ratings]
        cf_rmse = rmse(preds, actuals)

        def cf_recommend_fn(user_id: str, k: int) -> List[str]:
            recs = cf_model.recommend_for_user(user_id, top_k=k)
            return [item_id for item_id, _ in recs]

        cf_eval = evaluate_model(test_ratings, cf_recommend_fn, k=settings.TOP_K_DEFAULT)

        cb_model = ContentBasedModel()
        cb_info = cb_model.fit(items)

        mlflow.log_metric("cf_rmse", cf_rmse)
        mlflow.log_metric("cf_precision_at_k", cf_eval["precision_at_k"])
        mlflow.log_metric("cf_recall_at_k", cf_eval["recall_at_k"])
        mlflow.log_param("cf_n_users", cf_info["n_users"])
        mlflow.log_param("cf_n_items", cf_info["n_items"])
        mlflow.log_param("cb_n_items", cb_info["n_items"])

        # Baseline for drift detection: run the SAME hybrid ranking function
        # (app/ml/hybrid_ranking.py) used by live serving, over a sample of
        # real training users with their ACTUAL rated-item history AND their
        # ACTUAL A/B group weights. Using only the default "control" weights
        # for every baseline user left a residual gap: real live traffic is
        # a ~50/50 mix of control (0.6 CF / 0.4 content) and treatment (0.4 /
        # 0.6) users, so a control-only baseline was still measurably
        # different from a realistic mixed sample even with zero actual
        # model drift. Assigning each baseline user their real, deterministic
        # A/B group (compute_ab_group) closes this last gap.
        from app.ab_group import compute_ab_group

        user_rated_items = defaultdict(list)
        for u, i, _ in train_ratings:
            user_rated_items[u].append(i)

        sample_user_ids = list(cf_model.user_id_to_idx.keys())[:100]
        baseline_scores = []
        for uid in sample_user_ids:
            rated = user_rated_items.get(uid, [])
            group = compute_ab_group(uid)
            cf_w, cb_w = (0.4, 0.6) if group == "treatment" else (settings.HYBRID_CF_WEIGHT, settings.HYBRID_CB_WEIGHT)
            ranked, _, _ = rank_hybrid(
                cf_model, cb_model, uid, rated, set(rated),
                settings.TOP_K_DEFAULT, cf_w, cb_w, strategy="hybrid",
            )
            for item_id, _ in ranked:
                baseline_scores.append(cf_model.predict_score(uid, item_id))

        registry.set_models(cf_model, cb_model, baseline_scores)

        training_run = ModelTrainingRun(
            model_type="hybrid",
            num_users=cf_info["n_users"],
            num_items=cf_info["n_items"],
            num_interactions=len(all_ratings),
            rmse=cf_rmse,
            precision_at_k=cf_eval["precision_at_k"],
            recall_at_k=cf_eval["recall_at_k"],
            mlflow_run_id=run.info.run_id,
        )
        db.add(training_run)
        db.commit()

    return {
        "trained": True,
        "cf_rmse": round(cf_rmse, 4),
        "cf_precision_at_k": round(cf_eval["precision_at_k"], 4),
        "cf_recall_at_k": round(cf_eval["recall_at_k"], 4),
        "n_users": cf_info["n_users"],
        "n_items": cb_info["n_items"],
        "mlflow_run_id": run.info.run_id,
    }
