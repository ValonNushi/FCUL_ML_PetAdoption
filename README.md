# Learning about Pet Adoption — PetFinder.my

**Machine Learning (Aprendizagem Automática) 2026/27 — Faculdade de Ciências da Universidade de Lisboa (FCUL)**

**Group 85:** Valon Nushi · Igor Murta · Ana Rodrigues

The group created this repository to work together on the project and to share the code and the notebook: <https://github.com/ValonNushi/FCUL_ML_PetAdoption>.

---

## Context

[PetFinder.my](https://www.petfinder.my/) has been Malaysia's leading animal welfare platform since 2008, with a database of more than 150,000 animals. The dataset used here (`data/PetFinder_dataset.csv`) contains selected and modified data from the Kaggle competition [PetFinder.my Adoption Prediction](https://www.kaggle.com/c/petfinder-adoption-prediction/). Each row is one pet listing: its profile (type, age, breed, colours, size, health, fee, photos, …) and how quickly it was adopted.

The goal is to see **how far we can go in predicting and understanding PetFinder.my adoptions**, with supervised and unsupervised learning.

## Tasks

Everything is in one notebook, `AA_20262785_Project.ipynb`, with its HTML export (all outputs) in `AA_20262785_Project.html`.

| Task | Content | Code |
|---|---|---|
| **Task 0** — Know your data | loading the damaged CSV, exploration, cleaning, features | `src/task0_preprocessing.py` |
| **Task 1** — Supervised learning | Adoption, AdoptionSpeed (5 and 3 classes), cat/dog models | `src/task1_classification.py` |
| **Task 2** — Unsupervised learning | clustering adopted pets; segmenting rescuers | `src/task2_clustering.py` |

### Targets

| `AdoptionSpeed` | Meaning |
|---|---|
| 0 | adopted on the day it was listed |
| 1 | adopted within the first week (1–7 days) |
| 2 | adopted within the first month (8–30 days) |
| 3 | adopted in the second or third month (31–90 days) |
| 4 | not adopted after 100 days |

`Adoption` = 1 if `AdoptionSpeed` ∈ {0,1,2,3}, else 0. The 3-class grouping used in Task 1 is {0–1} ≤ 1 week, {2–3} 8–90 days, {4} not adopted.

## Repository structure

```
.
├── AA_20262785_Project.ipynb / .html   # Tasks 0, 1 and 2 (code, results, discussion)
├── src/
│   ├── task0_preprocessing.py        # loading the damaged CSV, cleaning, features, preprocessor
│   ├── task1_classification.py       # targets, grouped CV, metrics, 5 classifiers, plots
│   └── task2_clustering.py           # clustering features, metrics, rescuer segmentation, plots
├── tests/                            # 25 automatic checks (pytest)
├── data/                             # dataset and label files
├── requirements.txt / environment.yml
└── .gitignore
```

## How to run

```bash
git clone https://github.com/ValonNushi/FCUL_ML_PetAdoption.git
cd FCUL_ML_PetAdoption
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -v                                      # 25 passed, a few seconds
jupyter notebook AA_20262785_Project.ipynb
```

Run the notebook from the project folder (it imports `src/` and reads `data/`). A full run takes about 45–60 minutes on a laptop, most of it in the extra checks of section 1.2.5 (nested cross-validation and species-specific tuning). The package versions used are pinned in `requirements.txt` (Python 3.11 or newer); `environment.yml` creates the same environment with conda.

> ⚠️ `PetFinder_dataset.csv` cannot be read with a plain `pd.read_csv`: a spreadsheet program damaged it (trailing `;;;;;;;;;;`, extra quoting, descriptions split across lines). `src/task0_preprocessing.load_petfinder()` rebuilds all 14 993 records.

## Main results

**Task 1 — supervised** (5-fold cross-validation grouped by rescuer):

| Task | Best model | Macro F1 | Macro F1 (nested CV) | Random baseline | Other |
|---|---|---|---|---|---|
| Adoption (2 classes) | Random Forest | 0.673 | 0.674 | 0.506 | ROC AUC 0.765 |
| AdoptionSpeed (5 classes) | Random Forest | 0.306 | 0.307 | 0.202 | QWK 0.323 |
| AdoptionSpeed (3 classes) | Random Forest | 0.493 | 0.492 | 0.334 | balanced acc. 0.508 |

- Nested cross-validation changes macro F1 by at most 0.010 for any model, so tuning on the reported folds did not inflate the results in a meaningful way.
- Corrected resampled t-test (Nadeau & Bengio, 2003): random forest and logistic regression cannot be told apart on adoption and on the 3-class speed; on the ordinal 5-class target the forest's QWK advantage (p = 0.004) is significant within that task but not after a Holm correction over all 24 tests (adjusted p = 0.057), so it is suggestive rather than conclusive.
- Without `LogRescuerCount` (which may include later listings of the same rescuer) every model loses 0.005–0.033 in macro F1; the random forest stays best (adoption: AUC 0.743, macro F1 0.663).
- Grouping the folds by rescuer matters: a plain split gives AUC 0.796 instead of 0.765 for the same model.
- Specialised cat/dog models, tuned per species and tested on the same pets and folds, do not improve adoption prediction; the only consistent gain is for cats on the 5-class target (+0.021 macro F1 on average).

**Task 2 — unsupervised:**

- Adopted pets form six soft groups (K-Means, k = 6; silhouette 0.14), confirmed by a Gaussian mixture (ARI 0.81) and Ward clustering (ARI 0.61), and stable on random subsamples (mean ARI 0.82).
- The groups differ a little in speed (27–40 % adopted within a week; Cramér's V 0.087, 0.056 with one pet per rescuer), but **no clustering reproduces the speed classes** (ARI, NMI ≈ 0.01).
- Our own task, segmenting the 5 595 rescuers by how they list pets, gives segments with adoption rates from 57.5 % to 81.6 %. The association with adoption is clear, but for the speed of adopted pets the segments are no more informative than the pet clusters, and all of these associations are observational.

**Final Conclusion Connecting Supervised and Unsupervised Learning**

One of the most relevant findings of this project is the consistency between the supervised and unsupervised results.
Supervised learning identified predictive information distributed across animal, listing and rescuer characteristics. However, the moderate predictive performance, particularly for adoption speed, suggests that the available features capture only part of the adoption process.
Unsupervised learning supports this interpretation. Although animals can be grouped into recognisable profiles, these profiles do not naturally reproduce adoption speed categories.
The rescuer-related findings provide an additional connection between both approaches. Rescuer size emerged as an important predictive feature in supervised learning, while rescuer segmentation revealed groups with noticeably different adoption rates.
Together, these results suggest that adoption should not be understood exclusively as a consequence of an animal's individual characteristics. It is a broader process involving the animal, its presentation, the rescuer and potentially other contextual factors that are not captured in the dataset.
Nevertheless, these relationships are associative rather than causal. Higher adoption rates within particular rescuer segments do not establish that belonging to those segments directly causes better adoption outcomes.
