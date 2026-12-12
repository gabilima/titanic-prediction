"""Compare classifiers and feature sets with cross-validation on the training split.

Usage:
    python scripts/compare_models.py --data data/raw/train.csv

Uses the same 80/20 split as app.ml.train and only its 80% part, so the held-out
passengers play no role in the choice. Prints a Markdown table.
"""

import argparse
import warnings
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from app.ml.features import INPUT_CATEGORICAL, INPUT_COLUMNS, INPUT_NUMERICAL, TARGET, add_title
from app.ml.model import DEFAULT_PARAMS
from app.ml.train import RANDOM_STATE, TEST_SIZE, load_dataset


def add_title_and_family_size(passengers: pd.DataFrame) -> pd.DataFrame:
    out = add_title(passengers)
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    return out


FEATURE_SETS = {
    "inputs only": (INPUT_NUMERICAL, INPUT_CATEGORICAL),
    "+ title": (INPUT_NUMERICAL, [*INPUT_CATEGORICAL, "Title"]),
    "+ title + family size": ([*INPUT_NUMERICAL, "FamilySize"], [*INPUT_CATEGORICAL, "Title"]),
}

CLASSIFIERS = {
    "Logistic regression": lambda: LogisticRegression(max_iter=1000),
    "Random forest (100 trees, depth 10)": lambda: RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=RANDOM_STATE
    ),
    "Gradient boosting (100 trees, depth 3)": lambda: GradientBoostingClassifier(**DEFAULT_PARAMS),
    "Histogram gradient boosting": lambda: HistGradientBoostingClassifier(
        random_state=RANDOM_STATE
    ),
}


def build(numerical: list[str], categorical: list[str], classifier) -> Pipeline:
    columns = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numerical,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )
    return Pipeline(
        [
            ("derive", FunctionTransformer(add_title_and_family_size)),
            ("columns", columns),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--repeats", type=int, default=5, help="Repetitions of 5-fold CV")
    args = parser.parse_args()

    df = load_dataset(args.data)
    X_train, _, y_train, _ = train_test_split(
        df[INPUT_COLUMNS],
        df[TARGET],
        test_size=TEST_SIZE,
        stratify=df[TARGET],
        random_state=RANDOM_STATE,
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=RANDOM_STATE)

    print("| Classifier | Features | CV accuracy | CV ROC AUC |")
    print("|---|---|---:|---:|")
    for name, make in CLASSIFIERS.items():
        for feature_set, (numerical, categorical) in FEATURE_SETS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                scores = cross_validate(
                    build(numerical, categorical, make()),
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=["accuracy", "roc_auc"],
                )
            acc, auc = scores["test_accuracy"], scores["test_roc_auc"]
            print(
                f"| {name} | {feature_set} | {acc.mean():.3f} ± {acc.std():.3f} "
                f"| {auc.mean():.3f} ± {auc.std():.3f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
