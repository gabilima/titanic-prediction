import numpy as np
import pandas as pd
import pytest

from app.ml.features import add_title, guess_title, title_from_name


@pytest.mark.parametrize(
    ("name", "title"),
    [
        ("Braund, Mr. Owen Harris", "Mr"),
        ("Cumings, Mrs. John Bradley (Florence Briggs Thayer)", "Mrs"),
        ("Heikkinen, Miss. Laina", "Miss"),
        ("Palsson, Master. Gosta Leonard", "Master"),
        ("Aubart, Mme. Leontine Pauline", "Mrs"),
        ("Sagesser, Mlle. Emma", "Miss"),
        ("Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)", "Rare"),
        ("Uruchurtu, Don. Manuel E", "Rare"),
    ],
)
def test_title_from_name(name, title):
    assert title_from_name(name) == title


@pytest.mark.parametrize("name", [None, np.nan, "", "No title here", 42])
def test_title_from_name_without_a_usable_name(name):
    assert title_from_name(name) is None


@pytest.mark.parametrize(
    ("sex", "age", "title"),
    [
        ("male", 5.0, "Master"),
        ("male", 13.0, "Mr"),
        ("male", None, "Mr"),
        ("male", np.nan, "Mr"),
        ("female", 30.0, "Mrs"),
        ("female", 24.0, "Miss"),
        ("female", None, "Miss"),
    ],
)
def test_guess_title(sex, age, title):
    assert guess_title(sex, age) == title


def test_add_title_prefers_the_name_and_falls_back_to_sex_and_age():
    passengers = pd.DataFrame(
        {
            "Sex": ["female", "male", "male"],
            "Age": [40.0, 8.0, np.nan],
            "Name": ["Doe, Miss. Jane", None, np.nan],
        }
    )
    assert add_title(passengers)["Title"].tolist() == ["Miss", "Master", "Mr"]
    assert "Title" not in passengers  # the input is not modified


def test_add_title_without_a_name_column():
    passengers = pd.DataFrame({"Sex": ["female"], "Age": [30.0]})
    assert add_title(passengers)["Title"].tolist() == ["Mrs"]
