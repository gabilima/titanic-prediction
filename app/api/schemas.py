"""Request and response bodies. Field names follow the Kaggle Titanic columns."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Passenger(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "Pclass": 3,
                "Sex": "male",
                "Age": 22,
                "SibSp": 1,
                "Parch": 0,
                "Fare": 7.25,
                "Embarked": "S",
            }
        },
    )

    Pclass: Literal[1, 2, 3] = Field(description="Ticket class")
    Sex: Literal["male", "female"]
    Age: float | None = Field(default=None, ge=0, le=120, description="Missing values are imputed")
    SibSp: int = Field(ge=0, description="Siblings or spouses aboard")
    Parch: int = Field(ge=0, description="Parents or children aboard")
    Fare: float | None = Field(default=None, ge=0, description="Missing values are imputed")
    Embarked: Literal["C", "Q", "S"] | None = Field(
        default=None, description="Port of embarkation; missing values are imputed"
    )


class BatchRequest(BaseModel):
    passengers: list[Passenger] = Field(min_length=1)


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    survived: bool
    survival_probability: float = Field(ge=0, le=1)
    model_version: str


class BatchPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    predictions: list[Prediction]
    model_version: str


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    metadata: dict


class DriftReport(BaseModel):
    window_size: int
    min_samples: int
    psi: dict[str, float] | None
