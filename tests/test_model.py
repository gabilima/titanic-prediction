import pandas as pd
import pytest

from app.ml.model import TitanicModel
from app.ml.train import load_dataset, train


def test_training_reports_metrics_and_metadata(dataset):
    model, metrics = train(dataset)
    for name in ["accuracy", "precision", "recall", "f1", "roc_auc", "cv_accuracy_mean"]:
        assert 0 <= metrics[name] <= 1
    assert model.metadata["n_train"] + model.metadata["n_test"] == len(dataset)
    assert model.version != "unknown"


def test_model_learns_the_signal(dataset):
    _, metrics = train(dataset)
    # Synthetic survival depends strongly on sex; a working model beats chance clearly.
    assert metrics["roc_auc"] > 0.7


def test_save_and_load_roundtrip(dataset, tmp_path):
    model, _ = train(dataset)
    model.save(tmp_path)
    loaded = TitanicModel.load(tmp_path)
    sample = dataset.drop(columns="Survived").head(5)
    assert loaded.predict_proba(sample) == pytest.approx(model.predict_proba(sample))
    assert loaded.version == model.version


def test_load_without_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train one"):
        TitanicModel.load(tmp_path)


def test_predict_handles_missing_values(model_dir):
    model = TitanicModel.load(model_dir)
    row = pd.DataFrame(
        [
            {
                "Pclass": 2,
                "Sex": "female",
                "Age": None,
                "SibSp": 0,
                "Parch": 0,
                "Fare": None,
                "Embarked": None,
            }
        ]
    )
    (probability,) = model.predict_proba(row)
    assert 0 <= probability <= 1


def test_load_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Pclass": [1], "Sex": ["male"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_dataset(path)
