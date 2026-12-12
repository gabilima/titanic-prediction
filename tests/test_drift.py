import pandas as pd
import pytest

from app.monitoring.drift import MISSING, DriftMonitor, build_reference, psi


def test_psi_is_zero_for_identical_and_grows_with_shift():
    expected = {"a": 0.5, "b": 0.5}
    assert psi(expected, expected) == pytest.approx(0)
    small = psi(expected, {"a": 0.55, "b": 0.45})
    large = psi(expected, {"a": 0.95, "b": 0.05})
    assert 0 < small < 0.1 < large


def test_reference_covers_every_feature_and_sums_to_one(dataset):
    reference = build_reference(dataset)
    assert set(reference) == {"Age", "Fare", "SibSp", "Parch", "Pclass", "Sex", "Embarked"}
    for profile in reference.values():
        assert sum(profile["proportions"].values()) == pytest.approx(1)
    # Missing ages are their own bin, not dropped.
    assert reference["Age"]["proportions"][MISSING] == pytest.approx(0.2)


def test_monitor_waits_for_enough_samples(dataset):
    monitor = DriftMonitor(build_reference(dataset), window_size=50, min_samples=20)
    monitor.add(dataset.head(10).to_dict("records"))
    assert monitor.scores() is None
    monitor.add(dataset.head(100).to_dict("records"))
    assert len(monitor.window) == 50  # oldest rows fall out of the window


def test_monitor_separates_similar_from_shifted_traffic(dataset):
    reference = build_reference(dataset)
    similar = DriftMonitor(reference, window_size=300, min_samples=100)
    similar.add(dataset.sample(300, random_state=3).to_dict("records"))
    shifted = DriftMonitor(reference, window_size=300, min_samples=100)
    shifted_rows = dataset.sample(300, random_state=3).assign(Sex="female", Pclass=1, Age=None)
    shifted.add(shifted_rows.to_dict("records"))

    similar_scores, shifted_scores = similar.scores(), shifted.scores()
    assert max(similar_scores.values()) < 0.1
    for feature in ["Sex", "Pclass", "Age"]:
        assert shifted_scores[feature] > 0.25, feature
    # Features that did not change stay low.
    assert shifted_scores["Fare"] < 0.1


def test_categorical_values_match_between_training_and_serving(dataset):
    # Training data has Pclass as int; the API sends int too. Both become "1", "2", "3".
    reference = build_reference(dataset)
    monitor = DriftMonitor(reference, window_size=200, min_samples=1)
    rows = pd.DataFrame(dataset.drop(columns="Survived")).head(200).to_dict("records")
    monitor.add(rows)
    assert monitor.scores()["Pclass"] < 0.1
