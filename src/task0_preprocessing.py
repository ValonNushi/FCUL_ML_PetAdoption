"""
Task 0 - Know your data: loading, cleaning and feature engineering.

Group 85 (Valon Nushi, Igor Murta, Ana Rodrigues) - Machine Learning 2026/27, FCUL.

This module holds every step of Task 0 that produces data used later on:

    load_all()          -> read the (damaged) CSV and the three label files
    add_text_flags()    -> HasName / DescLength, derived from the free-text columns
    clean()             -> correct the errors found during the exploration
    engineer()          -> build the 25 features given to the models
    make_preprocessor() -> scikit-learn ColumnTransformer (impute, scale, one-hot)

The notebooks import these functions instead of repeating the code, so Task 1
and Task 2 always start from exactly the same cleaned data. The exploratory
plots stay in the notebook because they are part of the discussion, not of the
data pipeline.

Typical use
-----------
    from src.task0_preprocessing import prepare_data
    pets_clean, features, labels, log = prepare_data("data")
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =============================================================================
# 1. Loading the damaged CSV
# =============================================================================
# The file was re-saved by a spreadsheet program, which:
#   * appended ';;;;;;;;;;' to every line,
#   * wrapped most records in an extra pair of quotes (doubling the inner ones),
#   * split descriptions that contained ';' or line breaks over several lines.
# pd.read_csv therefore fails ("Expected 24 fields in line 483, saw 49").
#
# Instead of repairing ~15 000 lines by hand we rebuild each record using two
# patterns that every record has and that cannot appear in that form inside
# the free text:
#   * the END of a record:  ,<PetID: 9 hex chars>,<PhotoAmt>,<AdoptionSpeed>
#     followed by the spreadsheet junk and a newline;
#   * the RescuerID: exactly 32 lowercase hex characters.

# Splits the whole file into records. The capturing group keeps the last three
# fields, so they are not lost by re.split.
REC_END = re.compile(r'(,[0-9a-fA-F]{9},[^,\n]*,[^,\n;"]*)"*;*\r?\n')

# Splits ONE record into its parts. 'head' holds the 18 coded fields (Type ...
# State), 'desc' the description, which may contain anything (commas, quotes,
# line breaks), hence the greedy '.*' between two strict anchors.
REC = re.compile(
    r'^(?P<head>.*?),(?P<resc>[0-9a-f]{32}),(?P<video>[^,]*),(?P<desc>.*),'
    r'(?P<pet>[0-9a-fA-F]{9}),(?P<photo>[^,]*),(?P<speed>[^,]*)$',
    re.S,
)

HEAD_COLS = ["Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2",
             "Color3", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
             "Sterilized", "Health", "Quantity", "Fee", "State"]
TEXT_COLS = ["Name", "RescuerID", "Description", "PetID"]
ALL_COLS = HEAD_COLS + ["RescuerID", "VideoAmt", "Description", "PetID",
                        "PhotoAmt", "AdoptionSpeed"]


def load_petfinder(path):
    """Rebuild every record of PetFinder_dataset.csv and return a DataFrame.

    Raises an error if any record cannot be parsed, so a silent misalignment
    (a field shifted by one column) is impossible: pd.to_numeric would fail on
    the first text value found in a numeric column.
    """
    # Drop the (also damaged) header line; we know the column names.
    body = Path(path).read_text(encoding="utf-8").split("\n", 1)[1] + "\n"

    # re.split with a capturing group returns [text, end, text, end, ..., rest].
    pieces = REC_END.split(body)
    # Nothing may be left after the last record; otherwise some data was lost.
    assert pieces[-1].strip() == "", "unparsed text at the end of the file"
    records = [pieces[i] + pieces[i + 1] for i in range(0, len(pieces) - 1, 2)]

    rows = []
    for r in records:
        # Undo the spreadsheet quoting: remove the outer quote and turn the
        # doubled quotes ("") back into single ones.
        if r.startswith('"'):
            r = r[1:].replace('""', '"')
        m = REC.match(r.rstrip(';"')) or REC.match(r)
        if m is None:
            raise ValueError("could not parse record: " + r[:80])

        # Type is always the first field. The pet name may contain commas, but
        # the 16 numeric codes after it never do, so we split from the RIGHT.
        typ, rest = m["head"].split(",", 1)
        name, *nums = rest.rsplit(",", 16)

        # Descriptions that contained commas keep their own surrounding quotes.
        desc = m["desc"].strip()
        if len(desc) > 1 and desc[0] == desc[-1] == '"':
            desc = desc[1:-1]

        rows.append([typ, name, *nums, m["resc"], m["video"], desc,
                     m["pet"], m["photo"], m["speed"].strip('"')])

    df = pd.DataFrame(rows, columns=ALL_COLS)
    for c in df.columns:
        if c not in TEXT_COLS:
            df[c] = pd.to_numeric(df[c])   # fails loudly if a field is misaligned
    return df


def load_all(data_dir="data"):
    """Load the dataset plus the label files, and add the binary target.

    Returns
    -------
    pets : DataFrame with the 24 original columns + 'Adoption'
    labels : dict of lookup dictionaries (breed name/type, colour, state)
    """
    data_dir = Path(data_dir)
    pets = load_petfinder(data_dir / "PetFinder_dataset.csv")

    # Target required by the assignment: 1 = adopted (speed 0-3), 0 = not (4).
    pets["Adoption"] = (pets.AdoptionSpeed < 4).astype(int)

    breeds = pd.read_csv(data_dir / "breed_labels.csv")
    colors = pd.read_csv(data_dir / "color_labels.csv")
    states = pd.read_csv(data_dir / "state_labels.csv")
    labels = {
        "breed_name": dict(zip(breeds.BreedID, breeds.BreedName)),
        "breed_type": dict(zip(breeds.BreedID, breeds.Type)),   # 1 = dog, 2 = cat
        "color_name": {0: "None", **dict(zip(colors.ColorID, colors.ColorName))},
        "state_name": dict(zip(states.StateID, states.StateName)),
        "type_name": {1: "Dog", 2: "Cat"},
    }
    return pets, labels


# Human-readable meaning of the coded columns, used by the exploration plots.
CODES = {
    "Gender": {1: "Male", 2: "Female", 3: "Mixed group"},
    "MaturitySize": {1: "Small", 2: "Medium", 3: "Large", 4: "Extra large", 0: "Not specified"},
    "FurLength": {1: "Short", 2: "Medium", 3: "Long", 0: "Not specified"},
    "Vaccinated": {1: "Yes", 2: "No", 3: "Not sure"},
    "Dewormed": {1: "Yes", 2: "No", 3: "Not sure"},
    "Sterilized": {1: "Yes", 2: "No", 3: "Not sure"},
    "Health": {1: "Healthy", 2: "Minor injury", 3: "Serious injury", 0: "Not specified"},
}


# =============================================================================
# 2. Flags derived from the text columns
# =============================================================================
# Names such as "No Name", "Unknown" or "-" mean the pet has no real name.
NO_NAME = r"^(?:no\s*name|unnamed|unknown|nameless|none|-+|\?+|n/?a)$"


def add_text_flags(df):
    """Add HasName (0 = empty or placeholder name) and DescLength (characters).

    We keep only simple, explainable text features; the description content
    itself (words, sentiment) is not modelled in this project.
    """
    df = df.copy()
    name = df.Name.str.strip()
    placeholder = name.str.contains(NO_NAME, case=False, regex=True)
    df["HasName"] = (~(name.eq("") | placeholder)).astype(int)
    df["DescLength"] = df.Description.str.len()
    return df


# =============================================================================
# 3. Cleaning: correcting the errors found in the exploration
# =============================================================================
MIXED_BREED = 307   # 'Mixed Breed', the only breed code valid for both species


def clean(df, breed_type):
    """Correct breeds, implausible ages and repeated colours.

    Parameters
    ----------
    df : DataFrame returned by load_all (+ add_text_flags)
    breed_type : dict BreedID -> 1 (dog) / 2 (cat), from labels["breed_type"]

    Returns
    -------
    (clean DataFrame, dict with the number of rows changed by each rule)

    The targets (AdoptionSpeed, Adoption) are never modified.
    """
    df = df.copy()
    log = {}

    def valid(breed, animal_type):
        # A breed is valid if it is 'Mixed Breed' or belongs to the same species.
        return (breed == MIXED_BREED) | (breed.map(breed_type) == animal_type)

    # Rule 1 - invalid primary breed (code 0 or a breed of the other species).
    b1_bad = ~valid(df.Breed1, df.Type)
    b2_ok = (df.Breed2 > 0) & valid(df.Breed2, df.Type)
    # 1a: if the secondary breed is valid, it becomes the primary one.
    swap = b1_bad & b2_ok
    df.loc[swap, "Breed1"] = df.loc[swap, "Breed2"]
    df.loc[swap, "Breed2"] = 0
    # 1b: otherwise nothing usable is left: treat the pet as mixed breed.
    rest = b1_bad & ~swap
    df.loc[rest, "Breed1"] = MIXED_BREED

    # Rule 2 - secondary breed of the other species: impossible, so remove it.
    b2_bad = (df.Breed2 > 0) & ~valid(df.Breed2, df.Type)
    df.loc[b2_bad, "Breed2"] = 0

    # Rule 3 - Breed2 repeating Breed1 adds nothing and would wrongly mark a
    # pure-bred pet as "mixed" in IsMixedBreed.
    same = df.Breed2 == df.Breed1
    df.loc[same, "Breed2"] = 0

    log.update({"Breed1 replaced by Breed2": int(swap.sum()),
                "Breed1 set to Mixed (307)": int(rest.sum()),
                "Breed2 cleared (other species)": int(b2_bad.sum()),
                "Breed2 cleared (= Breed1)": int(same.sum())})

    # Rule 4 - ages above 200 months (212-255). 255 is the largest 1-byte value,
    # a typical "missing" placeholder, and one of these listings is "Three
    # Kittens". They become NaN and are imputed later INSIDE the pipeline, with
    # the median of the training folds only.
    age_bad = df.Age > 200
    df["Age"] = df.Age.astype(float)
    df.loc[age_bad, "Age"] = np.nan
    log["Age > 200 set to missing"] = int(age_bad.sum())

    # Rule 5 - a colour repeated in Color2/Color3 carries no information.
    # (Kept as a safety check; no such case exists in this file.)
    c2 = (df.Color2 == df.Color1) & (df.Color2 > 0)
    df.loc[c2, "Color2"] = 0
    c3 = ((df.Color3 == df.Color2) | (df.Color3 == df.Color1)) & (df.Color3 > 0)
    df.loc[c3, "Color3"] = 0
    log["repeated colours cleared"] = int(c2.sum() + c3.sum())
    return df, log


# =============================================================================
# 4. Feature engineering
# =============================================================================
# The four states with enough listings to estimate a reliable effect; every
# other state is grouped as 0 ("other").
TOP_STATES = [41326, 41401, 41327, 41330]   # Selangor, Kuala Lumpur, Pulau Pinang, Perak
N_TOP_BREEDS = 12                            # most frequent primary breeds kept by name


def engineer(df):
    """Build the 25 features used by the models from a cleaned DataFrame.

    Design choices (discussed in section 0.3 of the notebook):
      * skewed counts -> log1p, so a few extreme values do not dominate;
      * rare categories -> grouped as "other" (0), to avoid one-hot columns
        holding a handful of pets. The most frequent breeds/states are chosen
        on the whole table, outside the CV pipeline; section 1.1 of the notebook
        checks that every training fold would have chosen the same ones;
      * binary flags for effects seen in the exploration (free, video, name...).
    """
    out = pd.DataFrame(index=df.index)

    # --- the animal itself
    out["Type"] = df.Type - 1                       # 0 = dog, 1 = cat
    out["Age"] = df.Age                             # raw months: trees use thresholds
    out["LogAge"] = np.log1p(df.Age)                # log scale: better for linear models
    out["IsMixedBreed"] = ((df.Breed1 == MIXED_BREED) | (df.Breed2 > 0)).astype(int)
    top_breeds = df.Breed1.value_counts().index[:N_TOP_BREEDS]
    out["Breed1"] = df.Breed1.where(df.Breed1.isin(top_breeds), 0)   # 0 = other
    out["Gender"] = df.Gender
    out["Color1"] = df.Color1
    out["NumColors"] = 1 + (df.Color2 > 0).astype(int) + (df.Color3 > 0).astype(int)
    out["MaturitySize"] = df.MaturitySize           # ordinal 1..4 -> kept numeric
    out["FurLength"] = df.FurLength                 # ordinal 1..3 -> kept numeric
    out["Health"] = df.Health                       # ordinal 1..3 -> kept numeric
    for c in ["Vaccinated", "Dewormed", "Sterilized"]:
        out[c] = df[c]                              # yes/no/not sure -> one-hot later

    # --- the listing
    out["Quantity"] = df.Quantity
    out["IsGroup"] = (df.Quantity > 1).astype(int)
    out["LogFee"] = np.log1p(df.Fee)
    out["IsFree"] = (df.Fee == 0).astype(int)
    out["State"] = df.State.where(df.State.isin(TOP_STATES), 0)       # 0 = other
    out["PhotoAmt"] = df.PhotoAmt
    out["HasVideo"] = (df.VideoAmt > 0).astype(int)
    out["HasName"] = df.HasName
    out["LogDescLength"] = np.log1p(df.Description.str.len())
    out["DescWords"] = df.Description.str.split().str.len()

    # --- the rescuer: retrospective count of the rescuer's listings in the whole
    # dataset. It uses no target information, but it may include listings posted
    # AFTER the current pet (the data have no dates), so it is only legitimate
    # where a rescuer's total activity is known at prediction time. Section 1.2.5
    # of the notebook measures how much the models depend on it (ablation).
    out["LogRescuerCount"] = np.log1p(df.RescuerID.map(df.RescuerID.value_counts()))
    return out


# Column groups, each treated differently by the preprocessor.
NUMERIC = ["Age", "LogAge", "NumColors", "MaturitySize", "FurLength", "Health",
           "Quantity", "LogFee", "PhotoAmt", "LogDescLength", "DescWords",
           "LogRescuerCount"]
BINARY = ["Type", "IsMixedBreed", "IsGroup", "IsFree", "HasVideo", "HasName"]
NOMINAL = ["Breed1", "Gender", "Color1", "Vaccinated", "Dewormed", "Sterilized", "State"]


def make_preprocessor(binary=BINARY, numeric=NUMERIC, nominal=NOMINAL):
    """Return the ColumnTransformer shared by all models.

    Everything that LEARNS from the data (median, mean/sd, category list) lives
    here, so inside a Pipeline it is re-fitted on the training folds only. This
    is what prevents information from the test fold leaking into training.

      numeric -> median imputation (the 6 missing ages) -> standardisation
      binary  -> passed through unchanged (already 0/1)
      nominal -> one-hot encoding; unseen categories in a test fold are ignored
    """
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("bin", "passthrough", binary),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal),
    ])


# =============================================================================
# 5. One call for the whole Task 0 pipeline
# =============================================================================
def prepare_data(data_dir="data"):
    """Load, flag, clean and engineer in one call.

    Returns (pets_clean, features, labels, cleaning_log).
    """
    pets, labels = load_all(data_dir)
    pets = add_text_flags(pets)
    pets_clean, log = clean(pets, labels["breed_type"])
    features = engineer(pets_clean)
    return pets_clean, features, labels, log


if __name__ == "__main__":
    # Quick self-check:  python -m src.task0_preprocessing  (from the project root)
    import sys
    data = sys.argv[1] if len(sys.argv) > 1 else "data"
    pets_clean, feats, _, log = prepare_data(data)
    X = make_preprocessor().fit_transform(feats)
    print(f"records: {len(pets_clean)} | adoption rate: {pets_clean.Adoption.mean():.4f}")
    print("cleaning log:", log)
    print(f"features: {feats.shape} | model matrix: {X.shape}")
