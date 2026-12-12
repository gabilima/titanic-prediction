import json
import subprocess
import sys

import numpy as np
import pytest

from app.ml.model import TitanicModel
from app.ml.promote import decide
from app.ml.train import train


@pytest.fixture(scope="module")
def good_model(dataset):
    model, _ = train(dataset)
    return model


@pytest.fixture(scope="module")
def bad_model(dataset):
    # Same algorithm, but trained on shuffled labels: it has learned nothing.
    shuffled = dataset.assign(
        Survived=np.random.default_rng(0).permutation(dataset["Survived"].to_numpy())
    )
    model, _ = train(shuffled)
    return model


def test_first_model_is_promoted(good_model, dataset):
    decision = decide(good_model, None, dataset)
    assert decision.promote
    assert decision.champion is None


def test_better_challenger_is_promoted(good_model, bad_model, dataset):
    decision = decide(good_model, bad_model, dataset)
    assert decision.promote
    assert decision.challenger["roc_auc"] > decision.champion["roc_auc"]


def test_worse_challenger_is_rejected(good_model, bad_model, dataset):
    assert not decide(bad_model, good_model, dataset).promote


def test_retraining_on_the_same_data_promotes_nothing(good_model, dataset):
    retrained, _ = train(dataset)
    decision = decide(retrained, good_model, dataset)
    assert not decision.promote
    assert decision.challenger == decision.champion


def test_required_gain_is_respected(good_model, bad_model, dataset):
    gain = (
        decide(good_model, bad_model, dataset).challenger["roc_auc"]
        - decide(bad_model, None, dataset).challenger["roc_auc"]
    )
    assert not decide(good_model, bad_model, dataset, min_improvement=gain + 0.01).promote


def test_cli_exit_codes_and_report(good_model, bad_model, dataset, tmp_path):
    data = tmp_path / "train.csv"
    dataset.to_csv(data, index=False)
    good_model.save(tmp_path / "good")
    bad_model.save(tmp_path / "bad")

    def run(champion: str, challenger: str) -> int:
        command = [sys.executable, "-m", "app.ml.promote", "--data", str(data)]
        command += ["--champion-dir", str(tmp_path / champion)]
        command += ["--challenger-dir", str(tmp_path / challenger)]
        command += ["--report", str(tmp_path / "report.json")]
        return subprocess.run(command, capture_output=True).returncode

    assert run("bad", "good") == 0
    assert json.loads((tmp_path / "report.json").read_text())["promote"] is True
    assert run("good", "bad") == 1
    assert run("missing", "bad") == 0  # no champion yet


def test_registry_flow(dataset, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from app.ml import registry
    from app.ml.train import log_to_mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)  # artifacts land in tmp_path/mlruns
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")

    first, metrics = train(dataset)
    log_to_mlflow(first, metrics, tmp_path / "train.csv", register=True)
    assert registry.load(registry.CHAMPION, missing_ok=True) is None
    challenger = registry.load(registry.CHALLENGER)
    assert challenger.metadata["mlflow_run_id"] == first.metadata["mlflow_run_id"]

    assert registry.promote_challenger() == "1"
    second, metrics = train(dataset)
    log_to_mlflow(second, metrics, tmp_path / "train.csv", register=True)
    assert (
        registry.load(registry.CHALLENGER).metadata["mlflow_run_id"]
        != (registry.load(registry.CHAMPION).metadata["mlflow_run_id"])
    )

    exported = registry.export(registry.CHAMPION, tmp_path / "served")
    served = TitanicModel.load(exported)
    sample = dataset.drop(columns="Survived").head(5)
    assert served.predict_proba(sample) == pytest.approx(first.predict_proba(sample))
