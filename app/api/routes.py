"""HTTP endpoints."""

import anyio
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.schemas import (
    BatchPrediction,
    BatchRequest,
    DriftReport,
    ModelInfo,
    Passenger,
    Prediction,
)
from app.api.security import rate_limit
from app.core.config import get_settings
from app.ml.model import TitanicModel
from app.monitoring.metrics import record_predictions

# Probes stay open; everything under /api/v1 needs an API key (when configured)
# and counts against the rate limit.
router = APIRouter()
api_router = APIRouter(prefix="/api/v1", dependencies=[Depends(rate_limit)])


def _model(request: Request) -> TitanicModel:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Model is not loaded")
    return model


def _score(request: Request, model: TitanicModel, passengers: list[Passenger]) -> list[Prediction]:
    threshold = get_settings().prediction_threshold
    rows = [p.model_dump() for p in passengers]
    frame = pd.DataFrame(rows)
    probabilities = model.predict_proba(frame)
    survived = [p >= threshold for p in probabilities]
    record_predictions(probabilities, survived)
    drift = getattr(request.app.state, "drift", None)
    if drift is not None:
        drift.add(rows)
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


@api_router.get("/model", response_model=ModelInfo, tags=["model"])
def model_info(request: Request) -> ModelInfo:
    model = _model(request)
    return ModelInfo(model_version=model.version, metadata=model.metadata)


@api_router.get("/drift", response_model=DriftReport, tags=["model"])
def drift_report(request: Request) -> DriftReport:
    """PSI per feature for the recent requests; null until enough requests arrived."""
    _model(request)
    drift = getattr(request.app.state, "drift", None)
    if drift is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This model has no reference profile")
    return DriftReport(
        window_size=len(drift.window), min_samples=drift.min_samples, psi=drift.scores()
    )


async def _score_off_loop(request: Request, passengers: list[Passenger]) -> list[Prediction]:
    """Run inference in a worker thread, at most `inference_threads` at a time.

    The cap matters: with FastAPI's default pool of 40 threads, concurrent requests
    fight over the GIL and throughput drops by about half (see "Load test" in the README).
    """
    model = _model(request)
    limiter = getattr(request.app.state, "inference_limiter", None)
    return await anyio.to_thread.run_sync(_score, request, model, passengers, limiter=limiter)


@api_router.post("/predict", response_model=Prediction, tags=["model"])
async def predict(passenger: Passenger, request: Request) -> Prediction:
    return (await _score_off_loop(request, [passenger]))[0]


@api_router.post("/predict/batch", response_model=BatchPrediction, tags=["model"])
async def predict_batch(body: BatchRequest, request: Request) -> BatchPrediction:
    max_size = get_settings().max_batch_size
    if len(body.passengers) > max_size:
        raise HTTPException(422, f"Batch is limited to {max_size} passengers")
    predictions = await _score_off_loop(request, body.passengers)
    return BatchPrediction(predictions=predictions, model_version=predictions[0].model_version)
