"""Champion/challenger gate: promote a newly trained model only if it is better.

Both models are scored on the same held-out passengers (the 20% split that
app.ml.train sets aside), and the challenger must beat the champion's ROC AUC by at
least --min-improvement. Retraining on unchanged data gives the same model, so
nothing is promoted.

Two ways to name the models:

    # Model directories (used by the retraining workflow)
    python -m app.ml.promote --data data/raw/train.csv \\
        --champion-dir champion --challenger-dir artifacts

    # MLflow Model Registry aliases (needs the `tracking` extra)
    python -m app.ml.promote --data data/raw/train.csv --registry --export artifacts

Exit code 0 means "promote", 1 means "keep the champion".
"""

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from app.core.logging import configure_logging
from app.ml.features import INPUT_COLUMNS, TARGET
from app.ml.model import TitanicModel
from app.ml.train import RANDOM_STATE, TEST_SIZE, evaluate, load_dataset

logger = logging.getLogger(__name__)

DEFAULT_MIN_IMPROVEMENT = 0.001


@dataclass
class Decision:
    promote: bool
    reason: str
    challenger: dict[str, float]
    champion: dict[str, float] | None


def holdout_metrics(model: TitanicModel, df: pd.DataFrame) -> dict[str, float]:
    """Metrics on the same held-out split that training sets aside."""
    _, X_test, _, y_test = train_test_split(
        df[INPUT_COLUMNS],
        df[TARGET],
        test_size=TEST_SIZE,
        stratify=df[TARGET],
        random_state=RANDOM_STATE,
    )
    return {k: round(v, 4) for k, v in evaluate(y_test, model.predict_proba(X_test)).items()}


def decide(
    challenger: TitanicModel,
    champion: TitanicModel | None,
    df: pd.DataFrame,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
) -> Decision:
    new = holdout_metrics(challenger, df)
    if champion is None:
        return Decision(True, "no champion yet", new, None)
    old = holdout_metrics(champion, df)
    gain = new["roc_auc"] - old["roc_auc"]
    if gain >= min_improvement:
        return Decision(True, f"ROC AUC {old['roc_auc']} -> {new['roc_auc']}", new, old)
    return Decision(
        False,
        f"ROC AUC {old['roc_auc']} -> {new['roc_auc']}: below the required gain of "
        f"{min_improvement}",
        new,
        old,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--challenger-dir", type=Path)
    parser.add_argument("--champion-dir", type=Path, help="missing directory = no champion")
    parser.add_argument("--registry", action="store_true", help="use MLflow aliases instead")
    parser.add_argument("--export", type=Path, help="with --registry: write the champion here")
    parser.add_argument("--min-improvement", type=float, default=DEFAULT_MIN_IMPROVEMENT)
    parser.add_argument("--report", type=Path, help="write the decision as JSON")
    args = parser.parse_args()

    configure_logging(fmt="text")
    df = load_dataset(args.data)

    if args.registry:
        from app.ml import registry

        challenger = registry.load(registry.CHALLENGER)
        champion = registry.load(registry.CHAMPION, missing_ok=True)
    else:
        if args.challenger_dir is None:
            parser.error("--challenger-dir is required without --registry")
        challenger = TitanicModel.load(args.challenger_dir)
        champion = (
            TitanicModel.load(args.champion_dir)
            if args.champion_dir and args.champion_dir.exists()
            else None
        )

    decision = decide(challenger, champion, df, args.min_improvement)
    logger.info("%s: %s", "Promote" if decision.promote else "Keep the champion", decision.reason)
    if args.report:
        args.report.write_text(json.dumps(asdict(decision), indent=2))

    if args.registry:
        if decision.promote:
            registry.promote_challenger()
        if args.export:
            registry.export(registry.CHAMPION, args.export)
    return 0 if decision.promote else 1


if __name__ == "__main__":
    sys.exit(main())
