# Learning about Pet Adoption — PetFinder.my

**Machine Learning (Aprendizagem Automática) 2026/27 — Faculdade de Ciências da Universidade de Lisboa (FCUL)**

**Group 85:** Valon Nushi · Igor Murta · Ana Rodrigues

The group created this repository to work together on the project and to share the code and the notebook: <https://github.com/ValonNushi/FCUL_ML_PetAdoption>.

---

## Context

[PetFinder.my](https://www.petfinder.my/) has been Malaysia's leading animal welfare platform since 2008, with a database of more than 150,000 animals. The dataset used here (`data/PetFinder_dataset.csv`) contains selected and modified data from the Kaggle competition [PetFinder.my Adoption Prediction](https://www.kaggle.com/c/petfinder-adoption-prediction/). Each row is one pet listing: its profile (type, age, breed, colours, size, health, fee, photos, …) and how quickly it was adopted.

The goal is to see **how far we can go in predicting and understanding PetFinder.my adoptions**, with supervised and unsupervised learning.

## Tasks

Everything is in one notebook, `AA_202627_Project.ipynb`, with its HTML export (all outputs) in `AA_202627_Project.html`.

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
├── AA_202627_Project.ipynb / .html   # Tasks 0, 1 and 2 (code, results, discussion)
├── src/
│   ├── task0_preprocessing.py        # loading the damaged CSV, cleaning, features, preprocessor
│   ├── task1_classification.py       # targets, grouped CV, metrics, 5 classifiers, plots
│   └── task2_clustering.py           # clustering features, metrics, rescuer segmentation, plots
├── tests/                            # 20 automatic checks (pytest)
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
python -m pytest -v                                      # 20 passed, a few seconds
jupyter notebook AA_202627_Project.ipynb
```

Run the notebook from the project folder (it imports `src/` and reads `data/`). A full run takes about 6–10 minutes, most of it in the 15 grid searches of Task 1. A conda alternative is in `environment.yml`.

> ⚠️ `PetFinder_dataset.csv` cannot be read with a plain `pd.read_csv`: a spreadsheet program damaged it (trailing `;;;;;;;;;;`, extra quoting, descriptions split across lines). `src/task0_preprocessing.load_petfinder()` rebuilds all 14 993 records.

## Main results

**Task 1 — supervised** (5-fold CV grouped by rescuer):

| Task | Best model | Macro F1 | Random baseline | Other |
|---|---|---|---|---|
| Adoption (2 classes) | Random Forest | 0.673 | 0.506 | ROC AUC 0.765 |
| AdoptionSpeed (5 classes) | Random Forest | 0.306 | 0.202 | QWK 0.323 |
| AdoptionSpeed (3 classes) | Random Forest | 0.493 | 0.334 | balanced acc. 0.508 |

- Logistic regression is statistically tied with the random forest on the binary task.
- Accuracy is misleading here: k-NN has good accuracy but misses most non-adopted pets.
- Grouping the folds by rescuer matters. A plain split gives AUC 0.796 instead of 0.765 for the same model.
- Separate cat and dog models do not improve the strong models.

**Task 2 — unsupervised:**

- Adopted pets form six soft but stable groups (K-Means k = 6, confirmed by a Gaussian mixture and Ward clustering): unnamed pets, mixed-breed dogs from big rescuers, litters, older vaccinated adults, injured pets, young cats.
- The groups differ a little in speed (27–40 % adopted within a week, Cramér's V 0.087), but **no clustering reproduces the speed classes** (ARI, NMI ≈ 0.01).
- Our own task, **segmenting the 5 595 rescuers** by how they list pets, gives segments with adoption rates from 57.5 % to 81.6 % (Cramér's V 0.22). Who lists the pet matters more than what pet it is.
