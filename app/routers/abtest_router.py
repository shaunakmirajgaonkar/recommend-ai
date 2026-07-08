from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.services.abtest_service import get_ab_test_results

router = APIRouter(prefix="/api/abtest", tags=["ab-testing"])


@router.get("/results")
def ab_results(db: Session = Depends(get_db)):
    return get_ab_test_results(db)
