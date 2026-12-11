"""Load the supplied CSV and construct five-client benchmark partitions."""
import csv
import hashlib
from pathlib import Path

import numpy as np


COLUMNS = (
    "id", "age", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active", "cardio",
)

# The form and the data validator share the same input schema.
INPUTS = [
    dict(id="age", label="Age", min=18, max=100, step=.1, unit="years"),
    dict(id="gender", label="Gender (dataset field)", options=["Female", "Male"], first=1),
    dict(id="height", label="Height", min=120, max=220, step=.1, unit="cm"),
    dict(id="weight", label="Weight", min=30, max=220, step=.1, unit="kg"),
    dict(id="ap_hi", label="Systolic blood pressure", min=70, max=250, step=1, unit="mmHg"),
    dict(id="ap_lo", label="Diastolic blood pressure", min=40, max=150, step=1, unit="mmHg"),
    dict(id="cholesterol", label="Cholesterol category", options=["Normal", "Above normal", "Well above normal"], first=1),
    dict(id="gluc", label="Glucose category", options=["Normal", "Above normal", "Well above normal"], first=1),
    dict(id="smoke", label="Smoking", options=["No", "Yes"], first=0),
    dict(id="alco", label="Alcohol intake", options=["No", "Yes"], first=0),
    dict(id="active", label="Physically active", options=["No", "Yes"], first=0),
]
# Order matters here: Python and the browser must encode the same columns.
GROUPS = [
    dict(id="age", label="Age", ramps=[[29, 40], [40, 50], [50, 57], [57, 65]]),
    dict(id="gender", label="Gender (dataset field)", levels=[2]),
    dict(id="bmi", label="Body size (BMI)", ramps=[[15, 20], [20, 25], [25, 30], [30, 40], [40, 55]]),
    dict(id="ap_hi", label="Systolic blood pressure", ramps=[[90, 110], [110, 120], [120, 130],
         [130, 140], [140, 160], [160, 200], [200, 250]]),
    dict(id="ap_lo", label="Diastolic blood pressure", ramps=[[45, 65], [65, 75], [75, 85],
         [85, 95], [95, 110], [110, 150]]),
    dict(id="cholesterol", label="Cholesterol", levels=[2, 3]),
    dict(id="gluc", label="Glucose", levels=[2, 3]),
    dict(id="smoke", label="Smoking", levels=[1]),
    dict(id="alco", label="Alcohol intake", levels=[1]),
    dict(id="active", label="Physical activity", levels=[1]),
]
BMI_RANGE = (12, 70)
SPLIT_SEED = 2026
CLIENT_COUNT = 5
CLIENT_SEEDS = (11, 23, 37, 53, 71)
RAW_DATA_RELATIVE_PATH = Path("DATA/raw/cardio_train.csv")


def _group_slices():
    """Map each named feature group to its columns. Column zero is the intercept."""
    slices = {}
    start = 1
    for group in GROUPS:
        terms = group["ramps"] if "ramps" in group else group["levels"]
        stop = start + len(terms)
        slices[group["id"]] = slice(start, stop)
        start = stop
    return slices


GROUP_SLICES = _group_slices()


def encode(values):
    """Convert arrays of named inputs into the model's ordered design matrix."""
    columns = [np.ones_like(values["age"], dtype=float)]
    for group in GROUPS:
        value = values[group["id"]]
        if "ramps" in group:
            for lower, upper in group["ramps"]:
                fraction = (value - lower) / (upper - lower)
                columns.append(np.clip(fraction, 0, 1) - 0.5)
        else:
            for level in group["levels"]:
                columns.append((value == level).astype(float) - 0.5)
    return np.column_stack(columns)


def _read_numeric_records(path: Path):
    """Return parsed rows and the count of records that failed basic parsing."""
    rows, malformed = [], 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter=";")
        if tuple(next(reader, ())) != COLUMNS:
            raise ValueError("CSV must use the supplied semicolon-delimited schema.")
        for row in reader:
            try:
                numbers = [float(value) for value in row]
            except ValueError:
                malformed += 1
                continue
            if len(numbers) != len(COLUMNS) or not np.isfinite(numbers).all():
                malformed += 1
                continue
            rows.append(numbers)
    if not rows:
        raise ValueError("CSV contains no complete numeric records.")
    return rows, malformed


def _valid_record_mask(values):
    """Apply study range checks after age and BMI have been converted."""
    valid = np.isin(values["cardio"], [0, 1])
    for field in INPUTS:
        series = values[field["id"]]
        if "options" in field:
            valid &= np.isin(series, np.arange(len(field["options"])) + field["first"])
        else:
            valid &= (series >= field["min"]) & (series <= field["max"])
    valid &= (values["bmi"] >= BMI_RANGE[0]) & (values["bmi"] <= BMI_RANGE[1])
    valid &= values["ap_hi"] > values["ap_lo"]
    return valid


def preprocess(path: Path):
    """Return cleaned named columns and an audit before feature encoding."""
    rows, malformed = _read_numeric_records(path)
    values = dict(zip(COLUMNS, np.array(rows, dtype=float).T))
    values["age"] /= 365.25
    height_metres = values["height"] / 100
    values["bmi"] = np.divide(
        values["weight"],
        height_metres ** 2,
        out=np.full_like(values["weight"], np.inf),
        where=height_metres > 0,
    )
    valid = _valid_record_mask(values)
    if not valid.any():
        raise ValueError("CSV contains no records within the study's accepted ranges.")

    # A duplicate is the same measurements and label, regardless of row ID.
    valid_values = {key: series[valid] for key, series in values.items()}
    measurements_and_label = np.column_stack([valid_values[key] for key in COLUMNS[1:]])
    _, distinct = np.unique(measurements_and_label, axis=0, return_index=True)
    distinct.sort()
    if len(np.unique(valid_values["id"][distinct])) != len(distinct):
        raise ValueError("Duplicate IDs across distinct valid records.")
    clean = {key: series[distinct] for key, series in valid_values.items()}
    labels = clean["cardio"].astype(int)
    audit = {
        "raw": len(rows) + malformed,
        "malformed": malformed,
        "invalid": int((~valid).sum()),
        "duplicates": int(valid.sum()) - len(distinct),
        "clean": len(distinct),
        "positive_rate": float(labels.mean()),
        "age_min": float(clean["age"].min()),
        "age_max": float(clean["age"].max()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return clean, audit


def load(path: Path):
    """Return the encoded rows, binary labels, and an audit of excluded records."""
    clean, audit = preprocess(path)
    return encode(clean), clean["cardio"].astype(int), audit


def feature_column_names():
    """Name each design column in the same order returned by encode()."""
    names = ["intercept"]
    for group in GROUPS:
        field = group["id"]
        if "ramps" in group:
            names.extend(f"{field}_ramp_{lower}_{upper}" for lower, upper in group["ramps"])
        else:
            names.extend(f"{field}_is_{level}" for level in group["levels"])
    return names


def split(labels):
    """Stratified 70/10/20 split fixed for every run and condition."""
    rng = np.random.default_rng(SPLIT_SEED)
    splits = [[], [], []]  # train, validation, test
    for label in (0, 1):
        row_indices = rng.permutation(np.flatnonzero(labels == label))
        end_train = int(0.7 * len(row_indices))
        end_validation = int(0.8 * len(row_indices))
        for bucket, indices in zip(splits, np.split(row_indices, [end_train, end_validation])):
            bucket.extend(indices)
    return tuple(rng.permutation(bucket) for bucket in splits)


def partition(labels, seed, skew):
    """Allocate equal-size clients. Non-IID induces label-prevalence skew."""
    rng = np.random.default_rng(seed)
    size, extra = divmod(len(labels), CLIENT_COUNT)
    sizes = np.full(CLIENT_COUNT, size)
    sizes[:extra] += 1
    negatives, positives = (rng.permutation(np.flatnonzero(labels == label)) for label in (0, 1))
    offsets = np.linspace(-.35, .35, CLIENT_COUNT) if skew else np.zeros(CLIENT_COUNT)
    # Centre the offsets by client size so the class total stays fixed.
    expected_positives = sizes * (labels.mean() + offsets - (sizes @ offsets) / sizes.sum())
    quotas = np.floor(expected_positives).astype(int)
    leftover = len(positives) - quotas.sum()
    by_fraction = np.argsort(-(expected_positives - quotas), kind="stable")
    quotas[by_fraction[:leftover]] += 1
    assert np.all((quotas >= 0) & (quotas <= sizes))
    negative_groups = np.split(negatives, (sizes - quotas).cumsum()[:-1])
    positive_groups = np.split(positives, quotas.cumsum()[:-1])
    return [
        rng.permutation(np.concatenate((negative_rows, positive_rows)))
        for negative_rows, positive_rows in zip(negative_groups, positive_groups)
    ]
