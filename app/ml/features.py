"""Feature definitions and the preprocessing step shared by training and serving."""

import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "Survived"
# Columns the model reads from a passenger. `Name` is optional at serving time.
INPUT_NUMERICAL = ["Age", "Fare", "SibSp", "Parch"]
INPUT_CATEGORICAL = ["Pclass", "Sex", "Embarked"]
INPUT_COLUMNS = [*INPUT_NUMERICAL, *INPUT_CATEGORICAL, "Name"]
# Columns derived from the inputs inside the pipeline.
DERIVED_CATEGORICAL = ["Title"]

TITLES = ("Mr", "Mrs", "Miss", "Master")
# French and abbreviated forms of the common titles; everything else becomes "Rare".
TITLE_ALIASES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
_TITLE_PATTERN = re.compile(r",\s*([^.]+)\.")


def title_from_name(name: object) -> str | None:
    """'Braund, Mr. Owen Harris' -> 'Mr'. None when there is no usable name."""
    if not isinstance(name, str):
        return None
    match = _TITLE_PATTERN.search(name)
    if match is None:
        return None
    title = TITLE_ALIASES.get(match.group(1).strip(), match.group(1).strip())
    return title if title in TITLES else "Rare"


def guess_title(sex: object, age: object) -> str:
    """Title to use when the name is missing, from sex and age.

    The age cut-offs were chosen on the training split: they give the right title for
    96% of men and 70% of women there.
    """
    known_age = isinstance(age, int | float) and not pd.isna(age)
    if sex == "male":
        return "Master" if known_age and age < 13 else "Mr"
    return "Mrs" if known_age and age >= 25 else "Miss"


def add_title(passengers: pd.DataFrame) -> pd.DataFrame:
    out = passengers.copy()
    names = out["Name"] if "Name" in out else pd.Series(None, index=out.index, dtype=object)
    out["Title"] = [
        title_from_name(name) or guess_title(sex, age)
        for name, sex, age in zip(names, out["Sex"], out["Age"], strict=True)
    ]
    return out


def build_preprocessor() -> Pipeline:
    """Derive the title, then impute and scale numbers and one-hot encode categories.

    Unknown categories at serving time are ignored instead of raising, so a bad value
    degrades one prediction rather than failing the request.
    """
    numerical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("num", numerical, INPUT_NUMERICAL),
            ("cat", categorical, [*INPUT_CATEGORICAL, *DERIVED_CATEGORICAL]),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("derive", FunctionTransformer(add_title)), ("columns", columns)])
