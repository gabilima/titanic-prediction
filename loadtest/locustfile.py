"""Load test for the prediction API.

Two scenarios, run one at a time so their numbers do not mix:

    locust -f loadtest/locustfile.py --host http://localhost:8000 SinglePredictUser
    locust -f loadtest/locustfile.py --host http://localhost:8000 BatchPredictUser

Each simulated user sends its next request as soon as the previous one returns,
so the number of users is the number of requests in flight. If the server needs an
API key, pass it in the API_KEY environment variable.
"""

import os
import random

from locust import HttpUser, constant, task

BATCH_SIZE = 100


def random_passenger(rng: random.Random) -> dict:
    """A plausible passenger, with some fields missing like in the real data."""
    passenger = {
        "Pclass": rng.choice([1, 2, 3]),
        "Sex": rng.choice(["male", "female"]),
        "SibSp": rng.choice([0, 0, 0, 1, 1, 2]),
        "Parch": rng.choice([0, 0, 0, 1, 2]),
    }
    if rng.random() > 0.2:
        passenger["Age"] = round(rng.uniform(1, 75), 1)
    if rng.random() > 0.01:
        passenger["Fare"] = round(rng.uniform(5, 150), 2)
    if rng.random() > 0.01:
        passenger["Embarked"] = rng.choice(["S", "S", "S", "C", "Q"])
    return passenger


class _PredictUser(HttpUser):
    abstract = True
    wait_time = constant(0)

    def on_start(self):
        self.rng = random.Random()
        if os.environ.get("API_KEY"):
            self.client.headers["X-API-Key"] = os.environ["API_KEY"]


class SinglePredictUser(_PredictUser):
    @task
    def predict(self):
        self.client.post("/api/v1/predict", json=random_passenger(self.rng))


class BatchPredictUser(_PredictUser):
    @task
    def predict_batch(self):
        passengers = [random_passenger(self.rng) for _ in range(BATCH_SIZE)]
        self.client.post(
            "/api/v1/predict/batch",
            json={"passengers": passengers},
            name=f"/api/v1/predict/batch ({BATCH_SIZE})",
        )
