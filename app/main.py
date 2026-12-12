"""FastAPI application: loads the model at startup and serves predictions."""

import logging
import time
import uuid
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.routes import api_router, router
from app.api.security import TokenBucket
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.ml.model import TitanicModel
from app.monitoring.drift import DriftMonitor
from app.monitoring.metrics import HTTP_LATENCY, HTTP_REQUESTS, MODEL_INFO, update_drift_metrics

logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    app.state.inference_limiter = anyio.CapacityLimiter(settings.inference_threads)
    app.state.rate_limiter = (
        TokenBucket(settings.rate_limit_per_second, settings.rate_limit_burst)
        if settings.rate_limit_per_second > 0
        else None
    )
    if not settings.api_key_list:
        logger.warning("API_KEYS is empty: /api/v1 is open to anyone")
    try:
        app.state.model = TitanicModel.load(settings.model_dir)
        MODEL_INFO.labels(version=app.state.model.version).set(1)
        reference = app.state.model.metadata.get("reference")
        app.state.drift = (
            DriftMonitor(reference, settings.drift_window_size, settings.drift_min_samples)
            if reference
            else None
        )
        logger.info("Model loaded", extra={"model_version": app.state.model.version})
    except FileNotFoundError:
        # Start anyway so /health answers; /ready reports 503 until a model exists.
        app.state.model = None
        app.state.drift = None
        logger.exception("Model not found; serving without a model")
    yield


app = FastAPI(
    title=get_settings().app_name,
    description="Predicts the survival probability of a Titanic passenger.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start

    # Label by route template, not raw path, to keep metric cardinality bounded.
    route = request.scope.get("route")
    path = getattr(route, "path", "unmatched")
    if not request.url.path.startswith("/metrics"):
        HTTP_REQUESTS.labels(request.method, path, str(response.status_code)).inc()
        HTTP_LATENCY.labels(request.method, path).observe(elapsed)
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round(elapsed * 1000, 2),
            },
        )
    response.headers["X-Request-ID"] = request_id
    return response


app.include_router(router)
app.include_router(api_router)


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request) -> Response:
    update_drift_metrics(getattr(request.app.state, "drift", None))
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
