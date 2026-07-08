from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.training_service import train_models
from app.models import ModelTrainingRun

router = APIRouter(prefix="/api/train", tags=["training"])


@router.post("")
def train(db: Session = Depends(get_db)):
    return train_models(db)


@router.get("/history")
def training_history(limit: int = 10, db: Session = Depends(get_db)):
    runs = db.query(ModelTrainingRun).order_by(ModelTrainingRun.trained_at.desc()).limit(limit).all()
    return [
        {
            "model_type": r.model_type, "num_users": r.num_users, "num_items": r.num_items,
            "num_interactions": r.num_interactions, "rmse": r.rmse,
            "precision_at_k": r.precision_at_k, "recall_at_k": r.recall_at_k,
            "mlflow_run_id": r.mlflow_run_id, "trained_at": r.trained_at.isoformat(),
        }
        for r in runs
    ]
