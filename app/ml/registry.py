"""MLflow Model Registry helpers. Needs the `tracking` extra (pip install -e ".[tracking]").

Each training run with --register logs the model files and registers a new version of
MODEL_NAME with the alias "challenger". app.ml.promote moves the alias "champion" to it
when it beats the current champion. The API itself never talks to MLflow: `export`
writes the champion's files to a directory, which is what the API loads.

By default MLflow keeps everything in ./mlflow.db and ./mlruns; set
MLFLOW_TRACKING_URI to use a server.
"""

import shutil
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from app.ml.model import TitanicModel

MODEL_NAME = "titanic-survival"
CHAMPION = "champion"
CHALLENGER = "challenger"
# The model.joblib and model_metadata.json files the API loads, logged with each run.
FILES_ARTIFACT_PATH = "titanic_model"


def log_and_register(model: TitanicModel) -> str:
    """Log the model files to the active run, register a version, alias it as challenger."""
    with tempfile.TemporaryDirectory() as tmp:
        model.save(Path(tmp))
        mlflow.log_artifacts(tmp, artifact_path=FILES_ARTIFACT_PATH)
    info = mlflow.sklearn.log_model(
        model.pipeline,
        name="model",
        registered_model_name=MODEL_NAME,
        # Same trust model as model.joblib. MLflow's default (skops) refuses the
        # pipeline's custom title step unless every type is listed as trusted.
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )
    version = str(info.registered_model_version)
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHALLENGER, version)
    return version


def _version(alias: str, missing_ok: bool = False):
    try:
        return MlflowClient().get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException:
        if missing_ok:
            return None
        raise


def export(alias: str, output: Path) -> Path:
    """Copy the files of the version behind `alias` to `output`."""
    version = _version(alias)
    with tempfile.TemporaryDirectory() as tmp:
        local = mlflow.artifacts.download_artifacts(
            run_id=version.run_id, artifact_path=FILES_ARTIFACT_PATH, dst_path=tmp
        )
        output.mkdir(parents=True, exist_ok=True)
        for item in Path(local).iterdir():
            shutil.copy2(item, output / item.name)
    return output


def load(alias: str, missing_ok: bool = False) -> TitanicModel | None:
    if _version(alias, missing_ok) is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        return TitanicModel.load(export(alias, Path(tmp)))


def promote_challenger() -> str:
    version = _version(CHALLENGER).version
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    return str(version)
