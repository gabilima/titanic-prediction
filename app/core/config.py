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
    # Threads that run model inference at the same time in one process. Inference holds
    # the GIL most of the time, so more threads mostly add contention: scale with more
    # processes or replicas instead (see "Load test" in the README).
    inference_threads: int = 1
    # Drift is measured on the last `drift_window_size` passengers scored, once at
    # least `drift_min_samples` have arrived.
    drift_window_size: int = 500
    drift_min_samples: int = 100


@lru_cache
def get_settings() -> Settings:
    return Settings()
