"""
Task 1 - Supervised learning: predicting Adoption and AdoptionSpeed.

Group 85 (Valon Nushi, Igor Murta, Ana Rodrigues) - Machine Learning 2026/27, FCUL.

Contents
--------
    make_targets()          -> the three targets (2, 5 and 3 classes)
    CV                      -> StratifiedGroupKFold grouped by RescuerID
    fold_metrics()/qwk()    -> evaluation measures
    evaluate()              -> out-of-fold predictions + per-fold metrics
    dummy_baselines()       -> the floor every model must beat
    MODELS / tune()         -> 5 classifiers and their hyper-parameter grids
    compare()               -> final cross-validated comparison
    specialised_models()    -> cat-only and dog-only models vs the general one
    plot_*()                -> figures used in the notebook

Every model is a Pipeline (preprocessor + classifier), so scaling, imputation
and one-hot encoding are learned inside each training fold only.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .task0_preprocessing import BINARY, make_preprocessor

SEED = 42   # fixed seed: every split and every random model is reproducible

# =============================================================================
# 1. Targets
# =============================================================================
TASK_BIN = "Adoption (2 classes)"
TASK_5 = "AdoptionSpeed (5 classes)"
TASK_3 = "AdoptionSpeed (3 classes)"

CLASS_NAMES = {
    TASK_BIN: ["Not adopted", "Adopted"],
    TASK_5: ["0", "1", "2", "3", "4"],
    TASK_3: ["≤1 week", "8-90 days", "Not adopted"],
}


def make_targets(pets_clean):
    """Return {task name: target array}.

    The 3-class grouping {0-1, 2-3, 4} merges the tiny class 0 (2.7 % of pets)
    with class 1 and the two hardly separable middle classes 2 and 3.
    """
    speed = pets_clean.AdoptionSpeed
    y3 = pd.cut(speed, [-1, 1, 3, 4], labels=[0, 1, 2]).astype(int)
    return {TASK_BIN: pets_clean.Adoption.values,
            TASK_5: speed.values,
            TASK_3: y3.values}


# =============================================================================
# 2. Cross-validation design
# =============================================================================
# Grouped by rescuer: all pets of one rescuer fall in the same fold, so the
# model is always tested on rescuers it has never seen. Stratified: every fold
# keeps the class proportions. shuffle + seed -> reproducible folds.
CV = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def describe_folds(X, y, groups, cv=CV):
    """Table with fold sizes, rescuers shared between train/test (must be 0)
    and class shares, to show that the split does what we claim."""
    rows = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        rows.append({"fold": k + 1, "train": len(tr), "test": len(te),
                     "rescuers shared": len(set(groups[tr]) & set(groups[te])),
                     **{f"class {c} %": round(100 * (y[te] == c).mean(), 1)
                        for c in np.unique(y)}})
    return pd.DataFrame(rows)


# =============================================================================
# 3. Metrics
# =============================================================================
def qwk(y_true, y_pred):
    """Quadratic weighted kappa: agreement for ORDINAL classes. Predicting 3
    for a true 4 costs much less than predicting 0. Official Kaggle metric."""
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def fold_metrics(y_true, y_pred, proba, n_classes):
    """Metrics computed on one test fold.

    accuracy is kept for reference only: with 72 % adopted pets a constant
    prediction already reaches 0.72. Balanced accuracy and macro F1 weight
    every class equally, which is what matters with imbalanced classes.
    """
    m = {"accuracy": accuracy_score(y_true, y_pred),
         "balanced_acc": balanced_accuracy_score(y_true, y_pred),
         "f1_macro": f1_score(y_true, y_pred, average="macro")}
    if n_classes == 2:
        m["f1_not_adopted"] = f1_score(y_true, y_pred, pos_label=0)   # the minority class
        m["roc_auc"] = roc_auc_score(y_true, proba[:, 1])            # threshold-free ranking
    else:
        m["qwk"] = qwk(y_true, y_pred)
    return m


def evaluate(estimator, X, y, groups, cv=CV):
    """Cross-validate one estimator.

    Returns
    -------
    folds : DataFrame, one row of metrics per fold
    oof_pred, oof_proba : out-of-fold predictions for every pet (each pet is
        predicted by the model that did NOT see it), used for confusion
        matrices, ROC curves and the cat/dog comparison.
    """
    n_classes = len(np.unique(y))
    oof_pred = np.zeros(len(y), dtype=int)
    oof_proba = np.zeros((len(y), n_classes))
    rows = []
    # Only group-aware splitters use the groups (a plain StratifiedKFold would
    # just print a warning that it ignores them).
    split_groups = groups if "Group" in type(cv).__name__ else None
    for tr, te in cv.split(X, y, split_groups):
        est = clone(estimator).fit(X.iloc[tr], y[tr])      # fresh copy per fold
        oof_pred[te] = est.predict(X.iloc[te])
        oof_proba[te] = est.predict_proba(X.iloc[te])
        rows.append(fold_metrics(y[te], oof_pred[te], oof_proba[te], n_classes))
    return pd.DataFrame(rows), oof_pred, oof_proba


def dummy_baselines(X, targets, groups):
    """Majority-class and stratified-random baselines for every task."""
    rows = []
    for tname, y in targets.items():
        for strategy in ["most_frequent", "stratified"]:
            pipe = Pipeline([("prep", make_preprocessor()),
                             ("clf", DummyClassifier(strategy=strategy, random_state=SEED))])
            folds, _, _ = evaluate(pipe, X, y, groups)
            rows.append({"task": tname, "baseline": strategy, **folds.mean().round(3).to_dict()})
    return pd.DataFrame(rows)


# =============================================================================
# 4. Classifiers and hyper-parameter grids
# =============================================================================
# One model per category required by the assignment (tree, probabilistic,
# distance-based, linear) plus one ensemble. class_weight="balanced" gives more
# weight to errors on rare classes; GaussianNB and k-NN do not support it.
MODELS = {
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        {"clf__max_depth": [4, 6, 8, 12, None],          # tree size (None = grow fully)
         "clf__min_samples_leaf": [1, 20, 50]}),          # smallest leaf: limits over-fitting
    "Gaussian NB": (
        GaussianNB(),
        {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1, 1.0]}),   # variance added for stability
    "k-NN": (
        KNeighborsClassifier(n_jobs=-1),
        {"clf__n_neighbors": [5, 15, 31, 61],             # how many neighbours vote
         "clf__weights": ["uniform", "distance"]}),       # equal votes or closer = stronger
    "Logistic Regression": (
        LogisticRegression(class_weight="balanced", max_iter=3000),
        {"clf__C": [0.001, 0.01, 0.1, 1, 10]}),           # inverse regularisation strength
    "Random Forest": (
        RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=SEED),
        {"clf__max_depth": [10, 20, None],
         "clf__min_samples_leaf": [1, 5]}),
}

# Hyper-parameters shown in the summary tables.
SHOWN_PARAMS = {"max_depth", "min_samples_leaf", "var_smoothing", "n_neighbors", "weights", "C"}


def tune(X, y, groups, models=MODELS, cv=CV):
    """Grid search for every classifier, on the SAME grouped folds.

    Selection criterion: macro F1, so a model cannot win by favouring the
    majority class. Returns (best fitted pipelines, full grid results).
    """
    best, curves = {}, {}
    for name, (clf, grid) in models.items():
        gs = GridSearchCV(Pipeline([("prep", make_preprocessor()), ("clf", clf)]), grid,
                          scoring={"f1_macro": "f1_macro", "balanced_acc": "balanced_accuracy"},
                          refit="f1_macro", cv=cv, n_jobs=1)
        gs.fit(X, y, groups=groups)
        res = pd.DataFrame(gs.cv_results_)
        keep = [c for c in res if c.startswith("param_")] + [
            "mean_test_f1_macro", "std_test_f1_macro", "mean_test_balanced_acc", "mean_fit_time"]
        curves[name] = res[keep].rename(columns=lambda c: c.replace("param_clf__", ""))
        best[name] = gs.best_estimator_
    return best, curves


def best_params_table(best):
    """One row per model with the selected hyper-parameters."""
    return pd.DataFrame({
        n: {k.replace("clf__", ""): v for k, v in m.get_params().items()
            if k.startswith("clf__") and k.replace("clf__", "") in SHOWN_PARAMS}
        for n, m in best.items()}).T


def grid_summary(curves):
    """Range of CV macro F1 over each grid and the best configuration."""
    rows = []
    for name, d in curves.items():
        cols = [c for c in d.columns if not c.startswith(("mean_", "std_"))]
        cfg = d[cols].apply(lambda col: col.map(str)).agg(" / ".join, axis=1)
        s = d.mean_test_f1_macro.set_axis(cfg)
        rows.append({"model": name, "worst F1": s.min(), "best F1": s.max(),
                     "spread": s.max() - s.min(), "best config": s.idxmax()})
    return pd.DataFrame(rows).set_index("model").round(3)


def compare(best, X, y, groups):
    """Re-evaluate the tuned models; return (table 'mean ± sd', out-of-fold preds)."""
    rows, oof = [], {}
    for name, est in best.items():
        folds, pred, proba = evaluate(est, X, y, groups)
        oof[name] = (pred, proba)
        row = {"model": name}
        for c in folds:
            row[c] = f"{folds[c].mean():.3f} ± {folds[c].std():.3f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("model"), oof


def per_class_recall(oof, y, class_names):
    """Recall of every true class for every model (diagonal of the confusion matrix)."""
    return pd.DataFrame({n: recall_score(y, p, average=None) for n, (p, _) in oof.items()},
                        index=[f"recall {c}" for c in class_names]).T.round(3)


# =============================================================================
# 5. Specialised models for cats and dogs
# =============================================================================
def specialised_models(X, targets, groups, is_dog, best_by_task, oof_by_task):
    """Compare general and species-specific models on the SAME pets.

    general     -> out-of-fold predictions of the model trained on all pets,
                   scored on dogs only / cats only;
    specialised -> same pipeline and hyper-parameters, trained and validated
                   on one species only (no re-tuning, so any difference comes
                   from the data, not from extra tuning). 'Type' is constant
                   inside a species, so it is removed from the preprocessor.
    """
    bin_no_type = [b for b in BINARY if b != "Type"]
    rows = []
    for tname, y in targets.items():
        key = "roc_auc" if tname == TASK_BIN else "qwk"
        for species, mask in [("Dogs", is_dog), ("Cats", ~is_dog)]:
            Xs, ys, gs = X[mask].reset_index(drop=True), y[mask], groups[mask]
            for name, est in best_by_task[tname].items():
                spec = clone(est).set_params(prep=make_preprocessor(bin_no_type))
                folds, _, _ = evaluate(spec, Xs, ys, gs)
                gen_pred, gen_proba = oof_by_task[tname][name]
                gen = fold_metrics(ys, gen_pred[mask], gen_proba[mask], len(np.unique(y)))
                rows.append({"task": tname, "species": species, "model": name,
                             "F1 macro (general)": gen["f1_macro"],
                             "F1 macro (specialised)": folds.f1_macro.mean(),
                             f"{key} (general)": gen[key],
                             f"{key} (specialised)": folds[key].mean()})
    out = pd.DataFrame(rows)
    out["Δ F1 macro"] = out["F1 macro (specialised)"] - out["F1 macro (general)"]
    return out


# =============================================================================
# 6. Figures
# =============================================================================
GRID_AXES = {"Decision Tree": ("max_depth", "min_samples_leaf"),
             "Gaussian NB": ("var_smoothing", None),
             "k-NN": ("n_neighbors", "weights"),
             "Logistic Regression": ("C", None),
             "Random Forest": ("max_depth", "min_samples_leaf")}


def plot_curves(curves, title):
    """CV macro F1 (mean ± sd over the folds) for every grid point."""
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.4))
    for ax, (name, (xp, hue)) in zip(axes, GRID_AXES.items()):
        d = curves[name].copy()
        labels = [str(v) if v is not None and v == v else "None (full)" for v in d[xp].tolist()]
        order = list(dict.fromkeys(labels))
        d["_x"] = [order.index(lab) for lab in labels]
        d["_h"] = [str(v) for v in d[hue].tolist()] if hue else ["all"] * len(d)
        for h, dd in d.groupby("_h", sort=False):
            ax.errorbar(dd["_x"].to_numpy(float), dd.mean_test_f1_macro.to_numpy(float),
                        yerr=dd.std_test_f1_macro.to_numpy(float), marker="o", capsize=3,
                        label=f"{hue}={h}" if hue else None)
        if hue:
            ax.legend(fontsize=7, frameon=False)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=30, fontsize=8)
        ax.set(title=name, xlabel=xp, ylabel="CV macro F1" if name == "Decision Tree" else "")
    fig.suptitle(title + "  (mean ± sd over 5 grouped folds)", y=1.04)
    plt.show()


def plot_confusions(oof, y, labels, title):
    """Row-normalised confusion matrices: the diagonal is each class's recall."""
    fig, axes = plt.subplots(1, len(oof), figsize=(4 * len(oof), 3.9))
    for ax, (name, (pred, _)) in zip(axes, oof.items()):
        cm = confusion_matrix(y, pred, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False,
                    ax=ax, xticklabels=labels, yticklabels=labels, annot_kws={"size": 8})
        ax.set(title=name, xlabel="Predicted", ylabel="True" if ax is axes[0] else "")
        ax.tick_params(labelsize=8)
    fig.suptitle(title + " - row-normalised (each row = recall of the true class)", y=1.03)
    plt.show()


def plot_roc(oof, y):
    """Out-of-fold ROC curves of the binary task."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, (_, proba) in oof.items():
        fpr, tpr, _ = roc_curve(y, proba[:, 1])
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, proba[:, 1]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title="ROC curves (out-of-fold)")
    ax.legend(fontsize=8, frameon=False)
    plt.show()
