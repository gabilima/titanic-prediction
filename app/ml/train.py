"""Train the model, evaluate it on a held-out split and save the artifact.

Usage:
    python -m app.ml.train --data data/raw/train.csv --output artifacts
    python -m app.ml.train --data data/raw/train.csv --output artifacts --mlflow
    python -m app.ml.train --data data/raw/train.csv --output artifacts --register

With --mlflow (needs `pip install -e ".[tracking]"`), parameters, metrics and the model
are also logged to MLflow; by default to ./mlflow.db and ./mlruns, or to the server
in the MLFLOW_TRACKING_URI environment variable. --register also adds the model to the
MLflow Model Registry as the new challenger (see app.ml.promote).
"""

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from app.core.logging import configure_logging
from app.ml.features import INPUT_COLUMNS, TARGET
from app.ml.model import DEFAULT_PARAMS, TitanicModel, build_pipeline
from app.monitoring.drift import build_reference

logger = logging.getLogger(__name__)

TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in [*INPUT_COLUMNS, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df


def evaluate(y_true: pd.Series, proba: list[float], threshold: float = 0.5) -> dict[str, float]:
    y_pred = [int(p >= threshold) for p in proba]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def train(
    df: pd.DataFrame, params: dict[str, Any] | None = None
) -> tuple[TitanicModel, dict[str, float]]:
    params = params or DEFAULT_PARAMS
    X, y = df[INPUT_COLUMNS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(build_pipeline(params), X_train, y_train, cv=cv, scoring="accuracy")

    pipeline = build_pipeline(params).fit(X_train, y_train)
    model = TitanicModel(pipeline=pipeline)
    metrics = evaluate(y_test, model.predict_proba(X_test))
    metrics["cv_accuracy_mean"] = float(cv_scores.mean())
    metrics["cv_accuracy_std"] = float(cv_scores.std())

    trained_at = datetime.now(UTC)
    model.metadata = {
        "version": trained_at.strftime("%Y%m%d%H%M%S"),
        "trained_at": trained_at.isoformat(),
        "algorithm": type(pipeline.named_steps["classifier"]).__name__,
        "params": params,
        "features": INPUT_COLUMNS,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "test_metrics": {k: round(v, 4) for k, v in metrics.items()},
        "sklearn_version": sklearn.__version__,
        # Profile of the training inputs, used by the API to measure drift.
        "reference": build_reference(X_train),
    }
    return model, metrics


def log_to_mlflow(
    model: TitanicModel, metrics: dict[str, float], data_path: Path, register: bool = False
) -> None:
    """Log the run to MLflow; with `register`, also add it to the Model Registry."""
    import mlflow
    import mlflow.sklearn

    from app.ml import registry

    mlflow.set_experiment("titanic-survival")
    with mlflow.start_run() as run:
        model.metadata["mlflow_run_id"] = run.info.run_id
        mlflow.log_params(model.metadata["params"])
        mlflow.log_param("data_path", str(data_path))
        mlflow.log_metrics(metrics)
        if register:
            version = registry.log_and_register(model)
            logger.info("Registered %s version %s as challenger", registry.MODEL_NAME, version)
        else:
            mlflow.sklearn.log_model(
                model.pipeline,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--mlflow", action="store_true", help="also log the run to MLflow")
    parser.add_argument(
        "--register",
        action="store_true",
        help="log to MLflow and register the model as the new challenger",
    )
    args = parser.parse_args()

    configure_logging(fmt="text")
    df = load_dataset(args.data)
    logger.info("Loaded %d rows from %s", len(df), args.data)

    model, metrics = train(df)
    if args.mlflow or args.register:
        log_to_mlflow(model, metrics, args.data, register=args.register)
    model.save(args.output)

    logger.info("Saved model version %s to %s", model.version, args.output)
    for name, value in metrics.items():
        logger.info("  %-18s %.4f", name, value)


if __name__ == "__main__":
    main()
