"""Checks for Task 0. Run from the project folder with:  python -m pytest -v

Every expected value below is the one printed by the executed notebook.
If a test fails, the data file or the preprocessing has changed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.task0_preprocessing import (ALL_COLS, add_text_flags, clean, engineer,  # noqa: E402
                            load_all, make_preprocessor)

DATA = ROOT / "data"


@pytest.fixture(scope="module")
def loaded():
    pets, labels = load_all(DATA)
    return add_text_flags(pets), labels


@pytest.fixture(scope="module")
def cleaned(loaded):
    pets, labels = loaded
    return clean(pets, labels["breed_type"])


# ----------------------------------------------------------------------------- loading
def test_plain_read_csv_fails():
    """Documents why the custom loader exists."""
    import pandas as pd
    with pytest.raises(pd.errors.ParserError):
        pd.read_csv(DATA / "PetFinder_dataset.csv")


def test_record_count_and_columns(loaded):
    pets, _ = loaded
    assert len(pets) == 14993
    assert list(pets.columns[:24]) == ALL_COLS


def test_identifiers(loaded):
    pets, _ = loaded
    assert pets.PetID.is_unique
    assert pets.PetID.str.fullmatch(r"[0-9a-fA-F]{9}").all()
    assert pets.RescuerID.str.fullmatch(r"[0-9a-f]{32}").all()
    assert pets.RescuerID.nunique() == 5595


def test_no_missing_numeric(loaded):
    pets, _ = loaded
    num = pets.select_dtypes("number")
    assert num.isna().sum().sum() == 0


def test_coded_values_in_documented_range(loaded):
    pets, _ = loaded
    assert set(pets.Type) == {1, 2}
    assert set(pets.Gender) <= {1, 2, 3}
    assert set(pets.MaturitySize) <= {1, 2, 3, 4}
    assert set(pets.FurLength) <= {1, 2, 3}
    for c in ["Vaccinated", "Dewormed", "Sterilized", "Health"]:
        assert set(pets[c]) <= {1, 2, 3}
    assert set(pets.Color1) <= set(range(1, 8))
    assert set(pets.AdoptionSpeed) == {0, 1, 2, 3, 4}


def test_target_distribution(loaded):
    pets, _ = loaded
    counts = pets.AdoptionSpeed.value_counts().sort_index().tolist()
    assert counts == [410, 3090, 4037, 3259, 4197]
    assert pets.Adoption.mean() == pytest.approx(0.7201, abs=1e-4)
    assert pets.Type.value_counts().to_dict() == {1: 8132, 2: 6861}


def test_name_flags(loaded):
    pets, _ = loaded
    assert (pets.Name.str.strip() == "").sum() == 1257
    assert (pets.HasName == 0).sum() == 1353


# ----------------------------------------------------------------------------- cleaning
def test_cleaning_log(cleaned):
    _, log = cleaned
    assert log == {"Breed1 replaced by Breed2": 5,
                   "Breed1 set to Mixed (307)": 8,
                   "Breed2 cleared (other species)": 3,
                   "Breed2 cleared (= Breed1)": 1508,
                   "Age > 200 set to missing": 6,
                   "repeated colours cleared": 0}


def test_breeds_valid_after_cleaning(cleaned, loaded):
    df, _ = cleaned
    breed_type = loaded[1]["breed_type"]
    ok1 = (df.Breed1 == 307) | (df.Breed1.map(breed_type) == df.Type)
    assert ok1.all()
    has2 = df.Breed2 > 0
    ok2 = (df.Breed2[has2] == 307) | (df.Breed2[has2].map(breed_type) == df.Type[has2])
    assert ok2.all()
    assert not ((df.Breed2 == df.Breed1) & has2).any()


def test_ages_after_cleaning(cleaned):
    df, _ = cleaned
    assert df.Age.isna().sum() == 6
    assert df.Age.max() <= 200


def test_cleaning_does_not_touch_target(cleaned, loaded):
    df, _ = cleaned
    assert (df.AdoptionSpeed.values == loaded[0].AdoptionSpeed.values).all()


# ----------------------------------------------------------------------------- features
def test_features(cleaned):
    df, _ = cleaned
    f = engineer(df)
    assert f.shape == (14993, 25)
    assert f.drop(columns=["Age", "LogAge"]).isna().sum().sum() == 0
    assert f.Breed1.nunique() == 13            # top-12 breeds + 'other' (0)
    assert set(f.State) == {0, 41326, 41401, 41327, 41330}


def test_model_matrix(cleaned):
    df, _ = cleaned
    X = make_preprocessor().fit_transform(engineer(df))
    assert X.shape == (14993, 55)
    assert not np.isnan(X).any()
    # the 12 numeric columns come first and are standardised
    assert np.allclose(X[:, :12].mean(axis=0), 0, atol=1e-8)
    assert np.allclose(X[:, :12].std(axis=0), 1, atol=1e-6)
