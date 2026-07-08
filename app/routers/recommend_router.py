from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.recommender_service import get_recommendations
from app.services.interaction_service import log_served_recommendations

router = APIRouter(prefix="/api/recommend", tags=["recommendations"])


@router.get("/{user_external_ref}")
def recommend(user_external_ref: str, top_k: int = 10, strategy: str = "hybrid",
              use_cache: bool = True, db: Session = Depends(get_db)):
    result = get_recommendations(db, user_external_ref, top_k=top_k, strategy=strategy, use_cache=use_cache)

    if "recommendations" in result and not result.get("from_cache"):
        log_served_recommendations(
            db, user_external_ref, result["recommendations"],
            result["strategy"], result["ab_group"],
        )

    return result
