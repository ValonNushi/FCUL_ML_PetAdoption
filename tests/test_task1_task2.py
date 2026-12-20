"""Checks for the Task 1 and Task 2 modules. Run from the project folder:  python -m pytest -v

These are fast structural checks (a few seconds). They do not re-run the grid
searches of the notebooks; they verify that targets, folds, metrics and the
clustering matrices are built as described in the notebook (sections 1.1 and 2.1).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import task0_preprocessing as t0   # noqa: E402
from src import task1_classification as t1  # noqa: E402
from src import task2_clustering as t2      # noqa: E402


@pytest.fixture(scope="module")
def data():
    return t0.prepare_data(ROOT / "data")


# ----------------------------------------------------------------------------- Task 1
def test_targets(data):
    pets_clean, _, _, _ = data
    T = t1.make_targets(pets_clean)
    assert set(T) == {t1.TASK_BIN, t1.TASK_5, t1.TASK_3}
    assert np.bincount(T[t1.TASK_BIN]).tolist() == [4197, 10796]
    assert np.bincount(T[t1.TASK_3]).tolist() == [410 + 3090, 4037 + 3259, 4197]


def test_folds_are_grouped_and_stratified(data):
    pets_clean, features, _, _ = data
    y = pets_clean.AdoptionSpeed.values
    folds = t1.describe_folds(features, y, pets_clean.RescuerID.values)
    assert len(folds) == 5
    assert (folds["rescuers shared"] == 0).all()        # no rescuer in train AND test
    assert folds["test"].sum() == len(pets_clean)       # every pet tested exactly once
    for c in range(5):                                  # class shares within 0.5 pp
        assert folds[f"class {c} %"].max() - folds[f"class {c} %"].min() <= 0.5


def test_metrics_on_perfect_and_constant_predictions():
    y = np.array([0, 1, 1, 0, 1, 1])
    proba = np.c_[1 - y, y].astype(float)
    m = t1.fold_metrics(y, y, proba, 2)
    assert m["f1_macro"] == 1 and m["roc_auc"] == 1
    const = np.ones_like(y)
    m = t1.fold_metrics(y, const, np.c_[0 * y, 1 + 0 * y].astype(float), 2)
    assert m["balanced_acc"] == 0.5 and m["f1_not_adopted"] == 0
    assert t1.qwk(np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])) == 1


def test_five_classifiers_four_categories():
    assert len(t1.MODELS) == 5
    names = set(t1.MODELS)
    assert {"Decision Tree", "Gaussian NB", "k-NN", "Logistic Regression", "Random Forest"} == names


# ----------------------------------------------------------------------------- Task 2
def test_pet_matrix(data):
    pets_clean, features, _, _ = data
    X, y = t2.build_pet_matrix(pets_clean, features)
    assert X.shape == (10796, 18)
    assert list(X.columns) == t2.CLUSTER_FEATURES
    assert not X.isna().any().any()
    assert set(np.unique(y)) == {0, 1, 2, 3}            # adopted pets only
    Z = t2.standardise(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-8)


def test_rescuer_matrix(data):
    pets_clean, _, _, _ = data
    R, rate, n, speed = t2.build_rescuer_matrix(pets_clean)
    assert R.shape == (5595, 10)
    assert list(R.columns) == t2.RESCUER_FEATURES
    assert not R.isna().any().any()
    assert n.sum() == len(pets_clean)
    assert ((rate >= 0) & (rate <= 1)).all()


def test_external_metrics_sanity():
    y = np.repeat([0, 1, 2, 3], 50)
    perfect = t2.external_metrics(y, y)
    assert perfect["ARI"] == pytest.approx(1) and perfect["NMI"] == pytest.approx(1)
    rnd = t2.random_baseline(y, 4)
    assert abs(rnd["ARI"]) < 0.05


# ----------------------------------------------------------------------------- review checks
def test_corrected_ttest_is_more_conservative_than_plain():
    from scipy import stats
    a = np.array([0.70, 0.68, 0.72, 0.69, 0.71])
    b = np.array([0.69, 0.66, 0.71, 0.69, 0.69])
    diff, t, p = t1.corrected_ttest(a, b, n_train=12000, n_test=3000)
    p_plain = stats.ttest_rel(a, b).pvalue
    assert diff == pytest.approx(0.012)
    assert p > p_plain                     # the correction widens the variance


def test_without_feature_removes_only_that_column(data):
    _, features, _, _ = data
    est = {"Logistic Regression": t1.MODELS["Logistic Regression"][0]}
    from sklearn.pipeline import Pipeline
    best = {"Logistic Regression": Pipeline([("prep", t0.make_preprocessor()), ("clf", est["Logistic Regression"])])}
    p = t1.without_feature(best)["Logistic Regression"].named_steps["prep"].fit(features)
    names = [n.split("__", 1)[1] for n in p.get_feature_names_out()]
    assert "LogRescuerCount" not in names and len(names) == 54


def test_one_pet_per_rescuer_draws_are_independent_of_rescuer(data):
    pets_clean, features, _, _ = data
    X, y = t2.build_pet_matrix(pets_clean, features)
    lab = t2.fit_kmeans(t2.standardise(X), 6)
    resc = pets_clean.loc[pets_clean.AdoptionSpeed < 4, "RescuerID"].to_numpy()
    v, p, n = t2.one_pet_per_rescuer_test(lab, y, resc, n_draws=3)
    assert n == len(np.unique(resc))       # exactly one pet per rescuer
    assert ((v >= 0) & (v <= 1)).all()


def test_holm_matches_hand_computation():
    adj = t1.holm([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])


def test_cluster_profiles_accepts_non_consecutive_labels():
    import pandas as pd
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    prof, speed = t2.cluster_profiles(X, np.array([0, 2, 2, 0]), np.array([0, 1, 2, 3]))
    assert prof["n pets"].tolist() == [2, 2]
