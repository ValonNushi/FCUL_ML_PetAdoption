# Learning about Pet Adoption — PetFinder.my

**Machine Learning (Aprendizagem Automática) 2026/27 — Faculdade de Ciências da Universidade de Lisboa (FCUL)**

**Group 85:** Valon Nushi · Igor Murta · Ana Rodrigues

---

## Context

[PetFinder.my](https://www.petfinder.my/) has been Malaysia's leading animal welfare platform since 2008, with a database of more than 150,000 animals. It works with animal lovers, media, companies and global organisations to improve animal welfare.

The dataset used here (`PetFinder_dataset.csv`) contains selected and modified data from the Kaggle competition [PetFinder.my Adoption Prediction](https://www.kaggle.com/c/petfinder-adoption-prediction/). Each row is one pet listing, described by its profile (type, age, breed, colours, size, health, fee, photos, …) and labelled with how quickly it was adopted.

The goal of the project is to see **how far we can go in predicting and understanding PetFinder.my adoptions**, using both supervised and unsupervised learning.

## Tasks

| Task | Description | Status |
|---|---|---|
| **Task 0** — Know your data | Exploratory data analysis, data cleaning and preprocessing | ✅ Done |
| **Task 1** — Supervised learning | Predict `Adoption` (binary), `AdoptionSpeed` (5 classes and a 3-class grouping), and compare specialised cat/dog models | ✅ Done |
| **Task 2** — Unsupervised learning | Cluster adopted pets and characterise their adoption speed (internal and external metrics) + one open unsupervised task | ⏳ To do |

### Targets

`AdoptionSpeed` (original target):

| Value | Meaning |
|---|---|
| 0 | Adopted on the same day it was listed |
| 1 | Adopted within the 1st week (1–7 days) |
| 2 | Adopted within the 1st month (8–30 days) |
| 3 | Adopted in the 2nd or 3rd month (31–90 days) |
| 4 | Not adopted after 100 days |

`Adoption` (derived binary target): `1` if `AdoptionSpeed ∈ {0,1,2,3}`, `0` if `AdoptionSpeed = 4`.

3-class grouping used in Task 1: `{0–1}` ≤ 1 week · `{2–3}` 8–90 days · `{4}` not adopted.

## Repository structure

```
.
├── AA_202627_Project.ipynb   # main notebook: code, results and discussion
├── AA_202627_Project.html    # HTML export with all outputs
└── data/
    ├── PetFinder_dataset.csv # main dataset (14 993 pets)
    ├── breed_labels.csv      # BreedID → breed name, species
    ├── color_labels.csv      # ColorID → colour name
    └── state_labels.csv      # StateID → Malaysian state
```

## How to run

Requirements: Python 3, Jupyter, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`.

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook AA_202627_Project.ipynb
```

Keep the `data/` folder next to the notebook. A full run takes about 5 minutes (grid searches with cross-validation for 5 classifiers × 3 targets, plus the cat/dog models).

> ⚠️ **Loading the data:** `PetFinder_dataset.csv` cannot be read with a plain `pd.read_csv`. It was re-saved by a spreadsheet tool (trailing `;;;;;;;;;;` on every line, records wrapped in extra quotes, descriptions split on `;` and line breaks). The notebook contains a `load_petfinder()` function that rebuilds every record using the RescuerID and PetID patterns as anchors. All 14 993 records are recovered with no duplicates.

## Methodology (Tasks 0 and 1)

**Data cleaning**
- 13 invalid or cross-species primary breeds repaired (5 from a valid `Breed2`, 8 set to *Mixed Breed*); 1 508 redundant `Breed2 = Breed1` values cleared.
- 6 implausible ages (212–255 months; 255 is a typical "missing" sentinel) set to missing and imputed with the training-fold median.
- Skewed counts (fee, quantity, photos, description length, rescuer size) log-transformed or turned into flags; rare breeds and states grouped as "other".

**Feature engineering:** 25 features, including `IsMixedBreed`, `NumColors`, `IsFree`, `HasVideo`, `HasName`, `LogDescLength` and `LogRescuerCount` (number of listings of the rescuer).

**Validation design**
- `StratifiedGroupKFold` (5 folds) with **`RescuerID` as the group**: no rescuer appears in both training and test folds. Rescuers list many near-identical pets, so a plain k-fold would let the model recognise the rescuer and inflate the scores.
- All preprocessing (imputation, scaling, one-hot encoding) is inside a scikit-learn `Pipeline`, fitted on the training folds only.
- Class imbalance handled with `class_weight="balanced"` where supported. Models are compared on balanced accuracy, macro F1, per-class recall, ROC AUC (binary) and quadratic weighted kappa (ordinal speed target), always against dummy baselines.

**Classifiers** (one per category, each tuned with a small grid search):

| Category | Model |
|---|---|
| Tree | Decision Tree |
| Probabilistic | Gaussian Naive Bayes |
| Distance-based | k-Nearest Neighbours |
| Linear | Logistic Regression |
| Ensemble | Random Forest |

## Main results

| Task | Best model | Macro F1 | Stratified baseline | Other |
|---|---|---|---|---|
| Adoption (2 classes) | Random Forest | 0.673 | 0.506 | ROC AUC 0.765 |
| AdoptionSpeed (5 classes) | Random Forest | 0.306 | 0.202 | QWK 0.323 |
| AdoptionSpeed (3 classes) | Random Forest | 0.493 | 0.334 | Balanced acc. 0.508 |

Key findings:
- **Who lists the pet matters most.** Adoption rises from 56 % for one-off rescuers to 88 % for rescuers with more than 100 listings; listings per rescuer is the top random-forest feature.
- **Age and photos** are the strongest pet-level signals: 83 % adoption at 0–2 months vs ~57 % at 7–24 months; 37 % with no photo vs 82 % with more than 7.
- Random Forest and Logistic Regression are statistically tied on the binary task. **Accuracy is misleading**: k-NN looks competitive on accuracy but misses most non-adopted pets.
- Classes 2 and 3 (8–30 vs 31–90 days) are hardly separable with these features. The 3-class formulation is more learnable and more useful in practice.
- **Specialised cat/dog models do not help** for the strong models (changes within fold-to-fold noise); only Gaussian NB benefits consistently.

## Deadline and submission

Upload to Moodle before the end of **22 December 2026** as `AA20262785.zip` (notebook + HTML export with all outputs + any other required files).
