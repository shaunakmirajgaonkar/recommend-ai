"""
Central configuration. All values loaded from environment variables / .env
so the whole platform runs locally by default (SQLite, no Redis/Kafka
required - both degrade gracefully if unavailable).
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "RecommendAI"
    APP_VERSION: str = "1.0.0"

    # Database
    DATABASE_URL: str = "sqlite:///./storage/recommend_ai.db"

    # Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0

    # Kafka
    KAFKA_BOOTSTRAP_SERVERS: str = "localhost:9092"
    KAFKA_ENABLED: bool = False

    # MLflow
    MLFLOW_TRACKING_URI: str = "file:./storage/mlruns"

    # Recommendation engine
    CF_LATENT_FACTORS: int = 20
    HYBRID_CF_WEIGHT: float = 0.6
    HYBRID_CB_WEIGHT: float = 0.4
    TOP_K_DEFAULT: int = 10

    # Synthetic dataset seeding
    SEED_NUM_USERS: int = 200
    SEED_NUM_ITEMS: int = 150
    SEED_NUM_INTERACTIONS: int = 5000

    # Drift monitoring
    DRIFT_KS_THRESHOLD: float = 0.15


settings = Settings()
