"""Model artifact: build, save and load the full pipeline (preprocessing + classifier).

Preprocessing and classifier live in one scikit-learn Pipeline and are saved as one file,
so serving can never apply a different preprocessing than the one used in training.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from app.ml.features import FEATURES, build_preprocessor

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "model_metadata.json"

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
}


def build_pipeline(params: dict[str, Any] | None = None) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("classifier", RandomForestClassifier(**(params or DEFAULT_PARAMS))),
        ]
    )


@dataclass
class TitanicModel:
    pipeline: Pipeline
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", "unknown"))

    def predict_proba(self, passengers: pd.DataFrame) -> list[float]:
        """Probability of survival for each row."""
        return self.pipeline.predict_proba(passengers[FEATURES])[:, 1].tolist()

    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, model_dir / MODEL_FILENAME)
        (model_dir / METADATA_FILENAME).write_text(json.dumps(self.metadata, indent=2))

    @classmethod
    def load(cls, model_dir: Path) -> "TitanicModel":
        model_path = model_dir / MODEL_FILENAME
        if not model_path.exists():
            raise FileNotFoundError(
                f"No model found at {model_path}. Train one with `python -m app.ml.train`."
            )
        metadata_path = model_dir / METADATA_FILENAME
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        return cls(pipeline=joblib.load(model_path), metadata=metadata)
