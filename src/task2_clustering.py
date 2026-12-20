"""
Task 2 - Unsupervised learning: characterising adopted pets and their adoption speed.

Group 85 (Valon Nushi, Igor Murta, Ana Rodrigues) - Machine Learning 2026/27, FCUL.

Part 1 - clustering ADOPTED pets (AdoptionSpeed 0-3) and checking whether the
         clusters group pets with similar adoption speed:
    build_pet_matrix()    -> 18 interpretable features, adopted pets only
    scan_k()              -> internal + external metrics for k = 2..10
    internal_metrics()    -> silhouette, Davies-Bouldin, Calinski-Harabasz
    external_metrics()    -> ARI, NMI, homogeneity, completeness, V-measure, purity
    random_baseline()     -> external metrics for random labels (reference)
    cluster_profiles()    -> mean feature values and speed distribution per cluster
    association_test()    -> chi-square test and Cramer's V, cluster x speed

Part 2 - our own unsupervised task: segmenting RESCUERS by how they list pets,
         and checking whether the segments differ in adoption success:
    build_rescuer_matrix()

Plots used by the notebook are at the end of the file.

The target (AdoptionSpeed / Adoption) is NEVER used to build a clustering.
It is only used afterwards, as an external reference, to judge the clusters.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, homogeneity_completeness_v_measure,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEED = 42
SIL_SAMPLE = 5000   # silhouette is O(n^2): computed on a fixed random sample of 5 000 points

# =============================================================================
# 1. Feature matrix for clustering adopted pets
# =============================================================================
# Why a different matrix from Task 1?
#  * Distance-based clustering treats every column as an axis of equal weight
#    once standardised. The 55-column Task 1 matrix has ~40 one-hot columns
#    (breeds, states, colours), which would dominate the distances and produce
#    clusters such as "all Selangor pets".
#  * We therefore keep 18 compact, interpretable features: the characteristics
#    a potential adopter actually sees in a listing.
#  * Yes/no/not-sure answers become a single "yes" flag: for describing a
#    group of pets, "vaccinated or not" is what matters.
CLUSTER_FEATURES = ["Cat", "LogAge", "MaturitySize", "FurLength", "Health", "IsMixedBreed",
                    "Female", "Group", "Vaccinated", "Dewormed", "Sterilized", "LogQuantity",
                    "IsFree", "LogPhotos", "HasName", "LogDescLength", "LogRescuerCount",
                    "NumColors"]


def build_pet_matrix(pets_clean, features, adopted_only=True):
    """Return (X, y_speed) for clustering.

    X : DataFrame of the 18 features (unscaled, readable values)
    y_speed : AdoptionSpeed of the same pets (external reference only)

    The 6 missing ages are filled with the median log-age (only 6 of 10 796
    rows, so the choice has no visible effect).
    """
    mask = (pets_clean.AdoptionSpeed < 4) if adopted_only else pd.Series(True, index=pets_clean.index)
    d, f = pets_clean[mask], features[mask]
    X = pd.DataFrame({
        "Cat": f.Type,                                       # 1 = cat, 0 = dog
        "LogAge": f.LogAge.fillna(f.LogAge.median()),
        "MaturitySize": f.MaturitySize,
        "FurLength": f.FurLength,
        "Health": f.Health,
        "IsMixedBreed": f.IsMixedBreed,
        "Female": (d.Gender == 2).astype(int),
        "Group": (d.Gender == 3).astype(int),                # listing of several animals
        "Vaccinated": (d.Vaccinated == 1).astype(int),
        "Dewormed": (d.Dewormed == 1).astype(int),
        "Sterilized": (d.Sterilized == 1).astype(int),
        "LogQuantity": np.log1p(d.Quantity),
        "IsFree": f.IsFree,
        "LogPhotos": np.log1p(d.PhotoAmt),
        "HasName": f.HasName,
        "LogDescLength": f.LogDescLength,
        "LogRescuerCount": f.LogRescuerCount,
        "NumColors": f.NumColors,
    })
    return X.reset_index(drop=True), d.AdoptionSpeed.to_numpy()


def standardise(X):
    """z-scores: every feature gets mean 0 and sd 1, so none dominates the
    Euclidean distance just because of its units."""
    return StandardScaler().fit_transform(X)


# =============================================================================
# 2. Metrics
# =============================================================================
def internal_metrics(Z, labels):
    """Quality measured from the data alone (no target).

    silhouette        : -1..1, higher = points closer to their own cluster
    davies_bouldin    : >= 0,  lower  = compact, well-separated clusters
    calinski_harabasz : >= 0,  higher = between-cluster / within-cluster variance
    """
    return {"silhouette": silhouette_score(Z, labels, sample_size=min(SIL_SAMPLE, len(Z)),
                                           random_state=SEED),
            "davies_bouldin": davies_bouldin_score(Z, labels),
            "calinski_harabasz": calinski_harabasz_score(Z, labels)}


def purity(y, labels):
    """Share of pets that belong to the majority speed class of their cluster."""
    ct = pd.crosstab(labels, y)
    return ct.max(axis=1).sum() / ct.values.sum()


def external_metrics(y, labels):
    """Agreement between clusters and a known labelling (here: adoption speed).

    ARI  : 0 = random agreement, 1 = identical partitions (chance-corrected)
    NMI  : 0..1, shared information between clusters and classes
    homogeneity : each cluster holds a single class
    completeness: each class falls in a single cluster
    purity      : easy to read, but grows with k, so not used alone
    """
    h, c, v = homogeneity_completeness_v_measure(y, labels)
    return {"ARI": adjusted_rand_score(y, labels),
            "NMI": normalized_mutual_info_score(y, labels),
            "homogeneity": h, "completeness": c, "v_measure": v,
            "purity": purity(y, labels)}


def random_baseline(y, k, n_repeats=20):
    """External metrics of RANDOM cluster labels with k groups: what 'no
    relation at all' looks like. Purity in particular is never 0."""
    rng = np.random.RandomState(SEED)
    rows = [external_metrics(y, rng.randint(0, k, len(y))) for _ in range(n_repeats)]
    return pd.DataFrame(rows).mean()


# =============================================================================
# 3. Choosing k
# =============================================================================
def scan_k(Z, y, ks=range(2, 11)):
    """Fit K-Means for each k and collect inertia, internal and external metrics.

    n_init=10 runs K-Means from 10 random starts and keeps the best one, which
    makes the result stable against unlucky initialisations.
    """
    y_fast = (y <= 1).astype(int)          # adopted within a week vs later
    rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
        ext = external_metrics(y, km.labels_)
        rows.append({"k": k, "inertia": km.inertia_, **internal_metrics(Z, km.labels_),
                     "ARI (speed)": ext["ARI"], "NMI (speed)": ext["NMI"],
                     "NMI (fast/slow)": normalized_mutual_info_score(y_fast, km.labels_)})
    return pd.DataFrame(rows).set_index("k")


# =============================================================================
# 4. The three clustering algorithms
# =============================================================================
def fit_kmeans(Z, k):
    """Centroid-based: fast, scales to all 10 796 pets, assumes roughly
    spherical clusters of similar size."""
    return KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)


def fit_agglomerative(Z, k, sample_idx):
    """Hierarchical (Ward linkage): no initialisation, gives a full tree, but
    needs the n x n distance matrix, so it runs on a fixed random sample."""
    return AgglomerativeClustering(k, linkage="ward").fit_predict(Z[sample_idx])


def fit_gmm(Z, k):
    """Probabilistic (Gaussian mixture, diagonal covariances): soft
    assignments and elliptical clusters. Full covariances were tried and
    rejected: with many 0/1 features the covariance matrices become
    degenerate and the BIC is no longer meaningful."""
    gmm = GaussianMixture(k, covariance_type="diag", n_init=3, random_state=SEED).fit(Z)
    return gmm.predict(Z), gmm


# =============================================================================
# 5. Interpreting clusters
# =============================================================================
def cluster_profiles(X, labels, y):
    """Mean of every feature per cluster, cluster size, and speed distribution."""
    prof = X.groupby(labels).mean()
    prof["n pets"] = pd.Series(labels).value_counts().reindex(prof.index).to_numpy()
    speed = pd.crosstab(labels, y, normalize="index")
    speed.columns = [f"speed {c}" for c in speed.columns]
    speed["fast (0-1)"] = pd.Series(y <= 1).groupby(labels).mean().to_numpy()
    speed["mean speed"] = pd.Series(y).groupby(labels).mean().to_numpy()
    return prof, speed


def association_test(labels, y):
    """Chi-square test of independence between cluster and speed class, plus
    Cramer's V (0 = no association, 1 = perfect). With 10 000+ pets even a tiny
    association is 'significant', so the effect size V is what we interpret."""
    ct = pd.crosstab(labels, y)
    chi2, p, dof, _ = chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    return {"chi2": chi2, "dof": dof, "p_value": p, "cramers_v": v}


# =============================================================================
# 6. Part 2 - rescuer segmentation
# =============================================================================
RESCUER_FEATURES = ["LogListings", "ShareCats", "MeanLogAge", "LogMeanPhotos", "ShareFree",
                    "ShareIdentifiedBreed", "ShareVaccinated", "ShareWithName", "LogMeanDescLength",
                    "ShareGroups"]


def build_rescuer_matrix(pets_clean):
    """One row per rescuer, describing HOW they list pets (all pets, adopted or not).

    Returns (R features, adoption rate per rescuer, number of listings, mean speed).
    The adoption outcome is NOT among the features: it is kept aside to check
    afterwards whether the segments differ in success.
    """
    r = pets_clean.assign(
        Cat=(pets_clean.Type == 2).astype(int),
        LogAge=np.log1p(pets_clean.Age),
        Free=(pets_clean.Fee == 0).astype(int),
        # "Identified breed": primary breed is not the code 307 (Mixed Breed). Unlike
        # IsMixedBreed in Task 1 it ignores Breed2, so it is NOT a pure-breed flag.
        Pure=(pets_clean.Breed1 != 307).astype(int),
        Vacc=(pets_clean.Vaccinated == 1).astype(int),
        IsGroup=(pets_clean.Quantity > 1).astype(int))
    g = r.groupby("RescuerID")
    R = pd.DataFrame({
        "LogListings": np.log1p(g.size()),            # 1 listing ... 459 listings
        "ShareCats": g.Cat.mean(),
        "MeanLogAge": g.LogAge.mean(),
        "LogMeanPhotos": np.log1p(g.PhotoAmt.mean()),
        "ShareFree": g.Free.mean(),
        "ShareIdentifiedBreed": g.Pure.mean(),            # primary breed not coded "Mixed Breed"
        "ShareVaccinated": g.Vacc.mean(),
        "ShareWithName": g.HasName.mean(),
        "LogMeanDescLength": np.log1p(g.DescLength.mean()),
        "ShareGroups": g.IsGroup.mean(),
    })
    # A rescuer whose only pets had the implausible ages gets the median.
    R["MeanLogAge"] = R.MeanLogAge.fillna(R.MeanLogAge.median())
    return R, g.Adoption.mean(), g.size(), g.AdoptionSpeed.mean()


def segment_outcomes(labels, rate, n_listings, mean_speed):
    """Per segment: number of rescuers and pets, adoption rate weighted by listings."""
    df = pd.DataFrame({"seg": labels, "rate": rate.to_numpy(), "n": n_listings.to_numpy(),
                       "speed": mean_speed.to_numpy()})
    out = df.groupby("seg").apply(lambda s: pd.Series({
        "rescuers": len(s), "pets": s.n.sum(),
        "adoption rate (pets)": np.average(s.rate, weights=s.n),
        "mean AdoptionSpeed (pets)": np.average(s.speed, weights=s.n)}), include_groups=False)
    return out


# =============================================================================
# 7. Figures
# =============================================================================
def plot_k_selection(scan, chosen_k, title):
    """Elbow (inertia) + the three internal metrics + external NMI against k."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.4))
    specs = [("inertia", "Inertia (elbow)"), ("silhouette", "Silhouette ↑"),
             ("davies_bouldin", "Davies-Bouldin ↓"), ("calinski_harabasz", "Calinski-Harabasz ↑"),
             ("NMI (speed)", "NMI with AdoptionSpeed ↑")]
    for ax, (col, lab) in zip(axes, specs):
        ax.plot(scan.index, scan[col], "o-")
        ax.axvline(chosen_k, ls="--", c="grey", lw=1)
        ax.set(title=lab, xlabel="k")
    fig.suptitle(title, y=1.04)
    plt.show()


def plot_profiles(prof, feature_cols, names=None, title="Cluster profiles"):
    """Heatmap of cluster means as z-scores across clusters (colour) with the
    real mean values written in each cell."""
    P = prof[feature_cols]
    z = (P - P.mean()) / P.std(ddof=0).replace(0, 1)
    idx = [names.get(i, i) if names else i for i in P.index]
    plt.figure(figsize=(16, 0.55 * len(P) + 1.5))
    sns.heatmap(z.set_axis(idx), annot=P.round(2).values, fmt="", cmap="RdBu_r", center=0,
                cbar_kws={"label": "difference from other clusters (z)"}, annot_kws={"size": 8})
    plt.title(title)
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.show()


def plot_speed_by_cluster(speed, overall_fast, names=None, title="Adoption speed per cluster"):
    """Stacked bars of the speed classes inside each cluster."""
    cols = [c for c in speed.columns if c.startswith("speed ")]
    S = speed[cols].copy()
    S.index = [names.get(i, i) if names else i for i in S.index]
    ax = S.plot.barh(stacked=True, figsize=(10, 0.5 * len(S) + 1.5),
                     color=sns.color_palette("crest", len(cols)))
    for i, v in enumerate(speed["fast (0-1)"]):
        ax.text(1.01, i, f"fast {v:.0%}", va="center", fontsize=8)
    ax.axvline(overall_fast, ls="--", c="k", lw=1)
    ax.set(xlim=(0, 1.15), xlabel="share of pets (dashed line = overall share adopted within a week)",
           title=title)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.45))
    plt.tight_layout()
    plt.show()


def plot_pca(Z, labels, y, names=None, title="", n_points=4000):
    """2-D PCA projection coloured by cluster (left) and by speed (right).
    Only for visual intuition: 2 components keep a limited share of variance."""
    pca = PCA(2, random_state=SEED).fit(Z)
    P = pca.transform(Z)
    idx = np.random.RandomState(SEED).choice(len(Z), min(n_points, len(Z)), replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    lab = np.array([names.get(i, i) if names else i for i in labels])
    sns.scatterplot(x=P[idx, 0], y=P[idx, 1], hue=lab[idx], s=10, ax=axes[0], palette="tab10",
                    linewidth=0)
    sns.scatterplot(x=P[idx, 0], y=P[idx, 1], hue=y[idx], s=10, ax=axes[1], palette="viridis",
                    linewidth=0)
    ev = pca.explained_variance_ratio_
    for ax, t in zip(axes, ["coloured by cluster", "coloured by AdoptionSpeed"]):
        ax.set(xlabel=f"PC1 ({ev[0]:.0%} of variance)", ylabel=f"PC2 ({ev[1]:.0%})", title=t)
        ax.legend(fontsize=7, frameon=False, markerscale=2)
    fig.suptitle(title, y=1.02)
    plt.show()
    return ev


# =============================================================================
# 8. Additional checks added after the internal review
# =============================================================================
def subsample_stability(Z, k, n_runs=20, frac=0.8):
    """How stable is the K-Means partition on new samples?

    K-Means is refitted on n_runs random subsamples (80 % of the pets each);
    every refit is compared, on the pets it saw, with the partition obtained
    on all pets (ARI). Values close to 1 mean the same groups come back.
    """
    full = fit_kmeans(Z, k)
    rng = np.random.RandomState(SEED)
    aris = []
    for _ in range(n_runs):
        idx = rng.choice(len(Z), int(frac * len(Z)), replace=False)
        sub = KMeans(k, n_init=10, random_state=int(rng.randint(1_000_000))).fit_predict(Z[idx])
        aris.append(adjusted_rand_score(full[idx], sub))
    return np.array(aris)


def one_pet_per_rescuer_test(labels, y, rescuer_ids, n_draws=200):
    """Chi-square test that respects the dependence between pets of one rescuer.

    The plain chi-square test assumes independent pets, but pets of the same
    rescuer are not independent. Here each draw keeps ONE random pet per
    rescuer (so the pets are independent at rescuer level), and the test is
    repeated n_draws times. Returns Cramer's V and p-values of all draws.
    """
    df = pd.DataFrame({"lab": np.asarray(labels), "y": np.asarray(y), "r": np.asarray(rescuer_ids)})
    rng = np.random.RandomState(SEED)
    vs, ps = [], []
    for _ in range(n_draws):
        pick = df.groupby("r").sample(n=1, random_state=int(rng.randint(1_000_000)))
        a = association_test(pick.lab.to_numpy(), pick.y.to_numpy())
        vs.append(a["cramers_v"]); ps.append(a["p_value"])
    return np.array(vs), np.array(ps), len(pick)
