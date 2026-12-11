"""Materialize the exact data stages used by the HeartSheild AI benchmark."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from data import CLIENT_SEEDS, RAW_DATA_RELATIVE_PATH, SPLIT_SEED
from data import encode, feature_column_names, partition, preprocess, split
from tabular import sha256_file, write_table


PREPROCESSED_COLUMNS = {
    "id": "id",
    "age": "age_years",
    "gender": "gender",
    "height": "height_cm",
    "weight": "weight_kg",
    "bmi": "bmi",
    "ap_hi": "ap_hi_mmhg",
    "ap_lo": "ap_lo_mmhg",
    "cholesterol": "cholesterol",
    "gluc": "gluc",
    "smoke": "smoke",
    "alco": "alco",
    "active": "active",
    "cardio": "cardio",
}
SPLIT_NAMES = ("train", "validation", "test")


def export_stages(data_root):
    """Export raw lineage, model-ready splits, and each training client cohort."""
    raw = data_root / RAW_DATA_RELATIVE_PATH.relative_to("DATA")
    clean, audit = preprocess(raw)
    design = encode(clean)
    labels = clean["cardio"].astype(int)
    record_ids = np.array([format(value, ".17g") for value in clean["id"]])
    feature_names = feature_column_names()
    if len(feature_names) != design.shape[1]:
        raise ValueError("Feature names must match the encoded design width.")
    model_header = ["id", *feature_names, "cardio"]
    artifacts = {}

    def record_file(relative_path, count, **metadata):
        path = data_root / relative_path
        checksum = sha256_file(path)
        artifacts[relative_path] = {"rows": int(count), "sha256": checksum, **metadata}

    def save_model_rows(relative_path, indices, **metadata):
        rows = zip(record_ids[indices], *design[indices].T, labels[indices], strict=True)
        write_table(data_root / relative_path, model_header, rows)
        record_file(relative_path, len(indices), **metadata)

    record_file("raw/cardio_train.csv", audit["raw"], stage="raw")

    intermediate = {**clean, "id": record_ids, "cardio": labels}
    path = "preprocessed/cardio_preprocessed.csv"
    write_table(
        data_root / path,
        PREPROCESSED_COLUMNS.values(),
        zip(*(intermediate[name] for name in PREPROCESSED_COLUMNS), strict=True),
    )
    record_file(path, audit["clean"], stage="preprocessed")
    save_model_rows("processed/cardio_features.csv", np.arange(len(labels)), stage="processed")

    split_rows = dict(zip(SPLIT_NAMES, split(labels), strict=True))
    for name, indices in split_rows.items():
        save_model_rows(f"partitions/{name}.csv", indices, stage="split", split=name)

    training_rows = split_rows["train"]
    train_labels = labels[training_rows]
    for mode in ("iid", "noniid"):
        for seed in CLIENT_SEEDS:
            client_subsets = partition(train_labels, seed, skew=(mode == "noniid"))
            # Use plain CSV for the demonstrated seed. Compress the other full sets.
            extension = ".csv" if seed == CLIENT_SEEDS[0] else ".csv.gz"
            for client, local_indices in enumerate(client_subsets, start=1):
                indices = training_rows[local_indices]
                path = f"partitions/{mode}/seed_{seed}/client_{client}{extension}"
                save_model_rows(
                    path, indices, stage="client", mode=mode, seed=seed, client=client,
                    positives=int(labels[indices].sum()),
                )

    manifest = {
        "raw_audit": audit,
        "split_seed": SPLIT_SEED,
        "partition_seeds": CLIENT_SEEDS,
        "preprocessed_columns": list(PREPROCESSED_COLUMNS.values()),
        "model_columns": feature_names,
        "id_column": "id",
        "target_column": "cardio",
        "files": artifacts,
    }
    with TemporaryDirectory(dir=data_root) as temporary:
        staging = Path(temporary) / "manifest.json"
        staging.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.replace(data_root / "manifest.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "DATA",
        help="Directory with raw/cardio_train.csv that will receive the exports",
    )
    args = parser.parse_args()
    manifest = export_stages(args.data_root)
    print(f"Exported {len(manifest['files']) - 1} datasets and their manifest to {args.data_root}")


if __name__ == "__main__":
    main()
