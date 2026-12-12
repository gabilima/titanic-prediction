import pytest

from app.api.security import TokenBucket

PASSENGER = {"Pclass": 2, "Sex": "male", "Age": 40, "SibSp": 0, "Parch": 0}


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_token_bucket_allows_a_burst_then_refills():
    clock = FakeClock()
    bucket = TokenBucket(rate=2, burst=3, clock=clock)
    assert [bucket.acquire("a") for _ in range(3)] == [0, 0, 0]
    assert bucket.acquire("a") == pytest.approx(0.5)  # one token every 0.5 s
    clock.now = 0.5
    assert bucket.acquire("a") == 0
    assert bucket.acquire("a") > 0


def test_token_bucket_counts_each_client_separately():
    bucket = TokenBucket(rate=1, burst=1, clock=FakeClock())
    assert bucket.acquire("a") == 0
    assert bucket.acquire("a") > 0
    assert bucket.acquire("b") == 0


def test_token_bucket_never_stores_more_than_the_burst():
    clock = FakeClock()
    bucket = TokenBucket(rate=10, burst=2, clock=clock)
    bucket.acquire("a")
    clock.now = 1000
    assert [bucket.acquire("a") for _ in range(2)] == [0, 0]
    assert bucket.acquire("a") > 0


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("post", "/api/v1/predict", PASSENGER),
        ("post", "/api/v1/predict/batch", {"passengers": [PASSENGER]}),
        ("get", "/api/v1/model", None),
        ("get", "/api/v1/drift", None),
    ],
)
def test_api_routes_need_a_valid_key(make_client, method, path, body):
    client = make_client(API_KEYS="key-one, key-two")
    send = getattr(client, method)
    kwargs = {"json": body} if body is not None else {}
    assert send(path, **kwargs).status_code == 401
    assert send(path, headers={"X-API-Key": "wrong"}, **kwargs).status_code == 401
    assert send(path, headers={"X-API-Key": "key-one"}, **kwargs).status_code == 200
    assert send(path, headers={"X-API-Key": "key-two"}, **kwargs).status_code == 200


def test_probes_and_metrics_stay_open(make_client):
    client = make_client(API_KEYS="secret")
    for path in ("/health", "/ready", "/metrics"):
        assert client.get(path).status_code == 200, path


def test_without_keys_the_api_is_open(client):
    assert client.post("/api/v1/predict", json=PASSENGER).status_code == 200


def test_rate_limit_returns_429_with_retry_after(make_client):
    client = make_client(API_KEYS="a,b", RATE_LIMIT_PER_SECOND="0.1", RATE_LIMIT_BURST="2")
    key_a = {"X-API-Key": "a"}
    codes = [
        client.post("/api/v1/predict", json=PASSENGER, headers=key_a).status_code for _ in range(3)
    ]
    assert codes == [200, 200, 429]
    limited = client.post("/api/v1/predict", json=PASSENGER, headers=key_a)
    assert limited.status_code == 429
    assert 1 <= int(limited.headers["Retry-After"]) <= 10
    # Another key has its own budget, and probes are never limited.
    assert (
        client.post("/api/v1/predict", json=PASSENGER, headers={"X-API-Key": "b"}).status_code
        == 200
    )
    assert client.get("/ready").status_code == 200

    metrics = client.get("/metrics").text
    assert 'path="/api/v1/predict",status="429"' in metrics


def test_rejected_key_does_not_use_the_budget(make_client):
    client = make_client(API_KEYS="a", RATE_LIMIT_PER_SECOND="0.1", RATE_LIMIT_BURST="1")
    for _ in range(5):
        assert client.post("/api/v1/predict", json=PASSENGER).status_code == 401
    assert (
        client.post("/api/v1/predict", json=PASSENGER, headers={"X-API-Key": "a"}).status_code
        == 200
    )
