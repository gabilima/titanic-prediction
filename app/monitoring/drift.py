"""Input drift: compare recent requests with the training data, feature by feature.

At training time we store a reference profile of each feature: decile bin edges and
proportions for numbers, category proportions for categories (missing values are
their own bin). At serving time the last requests are kept in a fixed-size window and
compared with that profile using the Population Stability Index (PSI):

    PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)

A common rule of thumb reads PSI below 0.1 as stable, 0.1 to 0.25 as a moderate shift
and above 0.25 as a large shift.
"""

import math
import threading
from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from app.ml.features import INPUT_CATEGORICAL, INPUT_NUMERICAL

MISSING = "__missing__"
EPSILON = 1e-4  # keeps the log finite when a bin is empty on one side


def build_reference(df: pd.DataFrame) -> dict[str, Any]:
    """Profile of each feature in the training data, saved with the model."""
    reference: dict[str, Any] = {}
    for feature in INPUT_NUMERICAL:
        values = df[feature].dropna().to_numpy(dtype=float)
        # Inner decile edges; np.unique drops repeated edges (SibSp, Parch are mostly 0).
        edges = np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9))).tolist()
        reference[feature] = {
            "type": "numerical",
            "edges": edges,
            "proportions": _numerical_proportions(df[feature], edges),
        }
    for feature in INPUT_CATEGORICAL:
        reference[feature] = {
            "type": "categorical",
            "proportions": _categorical_proportions(df[feature]),
        }
    return reference


def _numerical_proportions(values: pd.Series, edges: list[float]) -> dict[str, float]:
    values = pd.to_numeric(values, errors="coerce")
    counts: dict[str, float] = {}
    missing = values.isna()
    bins = np.searchsorted(edges, values[~missing].to_numpy(dtype=float), side="right")
    for b in range(len(edges) + 1):
        counts[str(b)] = float((bins == b).sum())
    counts[MISSING] = float(missing.sum())
    total = len(values)
    return {k: v / total for k, v in counts.items()}


def _categorical_proportions(values: pd.Series) -> dict[str, float]:
    labels = values.astype(object).where(values.notna(), MISSING).astype(str)
    return labels.value_counts(normalize=True).to_dict()


def psi(expected: dict[str, float], actual: dict[str, float]) -> float:
    total = 0.0
    for key in set(expected) | set(actual):
        e = max(expected.get(key, 0.0), EPSILON)
        a = max(actual.get(key, 0.0), EPSILON)
        total += (a - e) * math.log(a / e)
    return total


class DriftMonitor:
    """Keeps the last `window_size` requests and computes PSI per feature.

    Each process keeps its own window, so with several replicas each pod reports
    drift for the traffic it received.
    """

    def __init__(self, reference: dict[str, Any], window_size: int = 500, min_samples: int = 100):
        self.reference = reference
        self.window: deque[dict[str, Any]] = deque(maxlen=window_size)
        self.min_samples = min_samples
        self._lock = threading.Lock()

    def add(self, rows: list[dict[str, Any]]) -> None:
        # Keep only the monitored features, so nothing else (such as names) is retained.
        trimmed = [{feature: row.get(feature) for feature in self.reference} for row in rows]
        with self._lock:
            self.window.extend(trimmed)

    def scores(self) -> dict[str, float] | None:
        """PSI per feature, or None while the window is smaller than `min_samples`."""
        with self._lock:
            if len(self.window) < self.min_samples:
                return None
            recent = pd.DataFrame(list(self.window))
        result = {}
        for feature, ref in self.reference.items():
            if ref["type"] == "numerical":
                actual = _numerical_proportions(recent[feature], ref["edges"])
            else:
                actual = _categorical_proportions(recent[feature])
            result[feature] = round(psi(ref["proportions"], actual), 4)
        return result
