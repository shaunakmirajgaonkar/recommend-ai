from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.data.seed_data import seed_synthetic_dataset
from app.models import User, Item, Interaction

router = APIRouter(prefix="/api/data", tags=["data"])


@router.post("/seed")
def seed(force: bool = False, db: Session = Depends(get_db)):
    return seed_synthetic_dataset(db, force=force)


@router.get("/summary")
def summary(db: Session = Depends(get_db)):
    return {
        "num_users": db.query(User).count(),
        "num_items": db.query(Item).count(),
        "num_interactions": db.query(Interaction).count(),
    }


@router.get("/users")
def list_users(limit: int = 50, db: Session = Depends(get_db)):
    users = db.query(User).limit(limit).all()
    return [{"external_ref": u.external_ref, "ab_group": u.ab_group} for u in users]


@router.get("/items")
def list_items(limit: int = 50, category: str = None, db: Session = Depends(get_db)):
    query = db.query(Item)
    if category:
        query = query.filter(Item.category == category)
    items = query.limit(limit).all()
    return [
        {"external_ref": i.external_ref, "title": i.title, "category": i.category, "tags": i.tags}
        for i in items
    ]
