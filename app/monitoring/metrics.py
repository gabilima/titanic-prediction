"""Prometheus metrics exposed at /metrics.

Besides request rate and latency, the service tracks the distribution of predicted
probabilities. A shift in that histogram is a cheap early signal of input drift.
"""

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "titanic_http_requests_total",
    "HTTP requests handled",
    ["method", "path", "status"],
)
HTTP_LATENCY = Histogram(
    "titanic_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTIONS = Counter(
    "titanic_predictions_total",
    "Passengers scored, by predicted outcome",
    ["outcome"],
)
PREDICTION_PROBABILITY = Histogram(
    "titanic_prediction_probability",
    "Predicted survival probability",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
FEATURE_PSI = Gauge(
    "titanic_feature_psi",
    "Population Stability Index of recent inputs against the training data",
    ["feature"],
)
DRIFT_WINDOW = Gauge(
    "titanic_drift_window_size",
    "Passengers currently in the drift window",
)
MODEL_INFO = Gauge(
    "titanic_model_info",
    "Model currently served (value is always 1)",
    ["version"],
)


def record_predictions(probabilities: list[float], survived: list[bool]) -> None:
    for probability, outcome in zip(probabilities, survived, strict=True):
        PREDICTION_PROBABILITY.observe(probability)
        PREDICTIONS.labels(outcome="survived" if outcome else "not_survived").inc()


def update_drift_metrics(monitor) -> None:
    if monitor is None:
        return
    DRIFT_WINDOW.set(len(monitor.window))
    scores = monitor.scores()
    for feature, value in (scores or {}).items():
        FEATURE_PSI.labels(feature=feature).set(value)
