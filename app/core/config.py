"""Runtime settings, read from environment variables (or a local .env file)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    app_name: str = "Titanic Survival Prediction API"
    environment: str = "development"
    log_level: str = "INFO"
    log_format: str = "json"  # "json" or "text"

    # Directory holding model.joblib and model_metadata.json (written by app.ml.train).
    model_dir: Path = PROJECT_ROOT / "artifacts"
    # A passenger is predicted to survive when the probability is at or above this value.
    prediction_threshold: float = 0.5
    max_batch_size: int = 1000


@lru_cache
def get_settings() -> Settings:
    return Settings()
