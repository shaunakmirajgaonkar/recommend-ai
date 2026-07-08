from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.monitor_service import check_for_drift, get_drift_history
from app.cache import is_available as redis_available
from app.kafka_producer import is_available as kafka_available
from app.services.model_registry import registry

router = APIRouter(prefix="/api/monitor", tags=["monitoring"])


@router.post("/drift-check")
def drift_check(db: Session = Depends(get_db)):
    return check_for_drift(db)


@router.get("/drift-history")
def drift_history(limit: int = 20, db: Session = Depends(get_db)):
    return get_drift_history(db, limit=limit)


@router.get("/status")
def system_status():
    return {
        "models_trained": registry.is_ready(),
        "redis_available": redis_available(),
        "kafka_available": kafka_available(),
    }
