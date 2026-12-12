"""HTTP endpoints."""

import pandas as pd
from fastapi import APIRouter, HTTPException, Request, status

from app.api.schemas import BatchPrediction, BatchRequest, ModelInfo, Passenger, Prediction
from app.core.config import get_settings
from app.ml.model import TitanicModel
from app.monitoring.metrics import record_predictions

router = APIRouter()


def _model(request: Request) -> TitanicModel:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not loaded")
    return model


def _score(model: TitanicModel, passengers: list[Passenger]) -> list[Prediction]:
    threshold = get_settings().prediction_threshold
    frame = pd.DataFrame([p.model_dump() for p in passengers])
    probabilities = model.predict_proba(frame)
    survived = [p >= threshold for p in probabilities]
    record_predictions(probabilities, survived)
    return [
        Prediction(survived=s, survival_probability=round(p, 4), model_version=model.version)
        for p, s in zip(probabilities, survived, strict=True)
    ]


@router.get("/health", tags=["ops"])
def health() -> dict:
    """Liveness: the process is up."""
    return {"status": "ok"}


@router.get("/ready", tags=["ops"])
def ready(request: Request) -> dict:
    """Readiness: the model is loaded and the service can take traffic."""
    model = _model(request)
    return {"status": "ready", "model_version": model.version}


@router.get("/api/v1/model", response_model=ModelInfo, tags=["model"])
def model_info(request: Request) -> ModelInfo:
    model = _model(request)
    return ModelInfo(model_version=model.version, metadata=model.metadata)


# Plain `def` (not `async def`): scikit-learn inference is CPU-bound, so FastAPI runs
# these handlers in its thread pool instead of blocking the event loop.
@router.post("/api/v1/predict", response_model=Prediction, tags=["model"])
def predict(passenger: Passenger, request: Request) -> Prediction:
    return _score(_model(request), [passenger])[0]


@router.post("/api/v1/predict/batch", response_model=BatchPrediction, tags=["model"])
def predict_batch(body: BatchRequest, request: Request) -> BatchPrediction:
    max_size = get_settings().max_batch_size
    if len(body.passengers) > max_size:
        raise HTTPException(422, f"Batch is limited to {max_size} passengers")
    model = _model(request)
    return BatchPrediction(predictions=_score(model, body.passengers), model_version=model.version)
