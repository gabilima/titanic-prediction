import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

PASSENGER = {
    "Pclass": 1,
    "Sex": "female",
    "Age": 29,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 80.0,
    "Embarked": "C",
}


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    assert body["model_version"]


def test_predict(client):
    response = client.post("/api/v1/predict", json=PASSENGER)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["survival_probability"] <= 1
    assert body["survived"] == (body["survival_probability"] >= 0.5)
    assert response.headers["X-Request-ID"]


def test_predict_accepts_missing_optional_fields(client):
    passenger = {k: v for k, v in PASSENGER.items() if k not in ("Age", "Fare", "Embarked")}
    assert client.post("/api/v1/predict", json=passenger).status_code == 200


def test_predict_rejects_invalid_input(client):
    for bad in [
        {**PASSENGER, "Pclass": 4},
        {**PASSENGER, "Sex": "unknown"},
        {**PASSENGER, "Age": -1},
        {**PASSENGER, "Embarked": "X"},
        {**PASSENGER, "unexpected": 1},
        {k: v for k, v in PASSENGER.items() if k != "Sex"},
    ]:
        assert client.post("/api/v1/predict", json=bad).status_code == 422, bad


def test_batch_predict(client):
    response = client.post("/api/v1/predict/batch", json={"passengers": [PASSENGER] * 3})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 3
    assert len({p["survival_probability"] for p in predictions}) == 1


def test_batch_limits(client, monkeypatch):
    assert client.post("/api/v1/predict/batch", json={"passengers": []}).status_code == 422
    monkeypatch.setenv("MAX_BATCH_SIZE", "2")
    from app.core.config import get_settings

    get_settings.cache_clear()
    response = client.post("/api/v1/predict/batch", json={"passengers": [PASSENGER] * 3})
    assert response.status_code == 422


def test_model_info(client):
    body = client.get("/api/v1/model").json()
    assert body["metadata"]["algorithm"] == "GradientBoostingClassifier"
    assert "test_metrics" in body["metadata"]


def test_metrics_endpoint_counts_predictions(client):
    client.post("/api/v1/predict", json=PASSENGER)
    response = client.get("/metrics", follow_redirects=False)
    assert response.status_code == 200
    text = response.text
    assert "titanic_predictions_total" in text
    assert 'path="/api/v1/predict"' in text
    assert "titanic_model_info" in text


def test_service_starts_without_model(tmp_path, monkeypatch):

    from app.core.config import get_settings

    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/api/v1/predict", json=PASSENGER).status_code == 503
    get_settings.cache_clear()


def test_metrics_scrapes_and_unknown_paths_are_not_counted_per_path(client):
    client.get("/metrics")
    client.get("/does-not-exist-123")
    text = client.get("/metrics").text
    assert 'path="/metrics' not in text
    assert "does-not-exist-123" not in text


def test_drift_endpoint_and_metrics(client, dataset):
    body = client.get("/api/v1/drift").json()
    assert body["psi"] is None
    assert body["window_size"] == 0

    shifted = {**PASSENGER, "Sex": "female", "Pclass": 1}
    client.post("/api/v1/predict/batch", json={"passengers": [shifted] * 150})
    body = client.get("/api/v1/drift").json()
    assert body["window_size"] == 150
    assert body["psi"]["Sex"] > 0.25

    text = client.get("/metrics").text
    assert 'titanic_feature_psi{feature="Sex"}' in text
    assert "titanic_drift_window_size 150.0" in text


def _max_concurrent_inferences(client, monkeypatch, requests: int) -> int:
    """Send requests in parallel and return how many inferences overlapped at most."""
    model = client.app.state.model
    original = model.predict_proba
    lock = threading.Lock()
    state = {"running": 0, "max": 0}

    def slow_predict_proba(frame):
        with lock:
            state["running"] += 1
            state["max"] = max(state["max"], state["running"])
        time.sleep(0.05)
        try:
            return original(frame)
        finally:
            with lock:
                state["running"] -= 1

    monkeypatch.setattr(model, "predict_proba", slow_predict_proba)
    with ThreadPoolExecutor(max_workers=requests) as pool:
        codes = list(
            pool.map(
                lambda _: client.post("/api/v1/predict", json=PASSENGER).status_code,
                range(requests),
            )
        )
    assert codes == [200] * requests
    return state["max"]


def test_inference_runs_one_at_a_time_by_default(client, monkeypatch):
    assert _max_concurrent_inferences(client, monkeypatch, requests=8) == 1


def test_inference_threads_setting_raises_the_cap(make_client, monkeypatch):
    client = make_client(INFERENCE_THREADS="3")
    assert _max_concurrent_inferences(client, monkeypatch, requests=8) == 3


def test_name_is_optional_and_used_for_the_title(client):
    boy = {**PASSENGER, "Sex": "male", "Age": None, "Pclass": 2}
    without_name = client.post("/api/v1/predict", json=boy)
    as_master = client.post("/api/v1/predict", json={**boy, "Name": "Doe, Master. Tom"})
    as_mister = client.post("/api/v1/predict", json={**boy, "Name": "Doe, Mr. Tom"})
    assert without_name.status_code == as_master.status_code == as_mister.status_code == 200
    # No name and unknown age: the title falls back to "Mr", so both answers match.
    assert without_name.json() == as_mister.json()


def test_drift_window_does_not_keep_names(client):
    client.post("/api/v1/predict", json={**PASSENGER, "Name": "Doe, Mrs. Jane"})
    (row,) = client.app.state.drift.window
    assert "Name" not in row
