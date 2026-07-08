from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.interaction_service import record_interaction

router = APIRouter(prefix="/api/interactions", tags=["interactions"])


class InteractionRequest(BaseModel):
    user_id: str
    item_id: str
    interaction_type: str  # "view" | "click" | "rating" | "purchase"
    rating: Optional[float] = None


@router.post("")
def create_interaction(payload: InteractionRequest, db: Session = Depends(get_db)):
    return record_interaction(
        db, payload.user_id, payload.item_id, payload.interaction_type, payload.rating
    )
