"""Shared fixtures. Tests use a small synthetic dataset, so they run offline and fast."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.ml.train import train


@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 300
    sex = rng.choice(["male", "female"], n)
    pclass = rng.choice([1, 2, 3], n)
    # Survival depends on sex and class, so the model has a real signal to learn.
    p_survive = 0.15 + 0.55 * (sex == "female") + 0.1 * (pclass == 1)
    df = pd.DataFrame(
        {
            "Survived": (rng.random(n) < p_survive).astype(int),
            "Pclass": pclass,
            "Sex": sex,
            "Age": rng.uniform(1, 70, n).round(),
            "SibSp": rng.integers(0, 4, n),
            "Parch": rng.integers(0, 3, n),
            "Fare": rng.uniform(5, 200, n).round(2),
            "Embarked": rng.choice(["C", "Q", "S"], n),
        }
    )
    # Missing values, as in the real data.
    df.loc[df.sample(frac=0.2, random_state=1).index, "Age"] = np.nan
    df.loc[df.sample(n=2, random_state=2).index, "Embarked"] = np.nan
    return df


@pytest.fixture(scope="session")
def model_dir(dataset, tmp_path_factory):
    model, _ = train(dataset)
    path = tmp_path_factory.mktemp("artifacts")
    model.save(path)
    return path


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    from app.core.config import get_settings

    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
    get_settings.cache_clear()
