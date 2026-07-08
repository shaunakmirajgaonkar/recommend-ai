"""
RecommendAI - entry point. Wires up all routers, initializes the local
database, and serves the single-page dashboard. Everything runs on your
machine: FastAPI (this process), scikit-learn (ML models), SQLite/Postgres
(local DB), Redis (optional caching), Kafka (optional event streaming),
MLflow (local experiment tracking). No external API calls required.
"""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.config import settings
from app.database import init_db
from app.routers import data_router, train_router, recommend_router, interactions_router, abtest_router, monitor_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("recommendai.main")

app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data_router.router)
app.include_router(train_router.router)
app.include_router(recommend_router.router)
app.include_router(interactions_router.router)
app.include_router(abtest_router.router)
app.include_router(monitor_router.router)


@app.on_event("startup")
def on_startup():
    init_db()
    logger.info(f"{settings.APP_NAME} v{settings.APP_VERSION} starting up")
    logger.info(f"Database: {settings.DATABASE_URL}")
    logger.info(f"MLflow tracking: {settings.MLFLOW_TRACKING_URI}")


@app.get("/api/health")
def health():
    return {"status": "ok", "app": settings.APP_NAME, "version": settings.APP_VERSION}


# ---- Serve the frontend (single-page dashboard) ----
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
def root():
    return FileResponse("frontend/index.html")
