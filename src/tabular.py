"""Read and write the project's reproducible CSV artifacts."""

import csv
import gzip
import hashlib
import io
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_table(path, headers, rows):
    """Replace a CSV or gzip CSV only after it has been written in full."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staging = Path(temporary) / path.name
        if path.suffix == ".gz":
            # A stable gzip header allows identical inputs to produce identical files.
            with staging.open("wb") as output:
                with gzip.GzipFile(filename="", mode="wb", fileobj=output, compresslevel=4, mtime=0) as compressed:
                    with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                        _write_rows(stream, headers, rows)
        else:
            with staging.open("w", encoding="utf-8", newline="") as stream:
                _write_rows(stream, headers, rows)
        staging.replace(path)


def _write_rows(stream, headers, rows):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)


def read_model_rows(data_root, relative_path, manifest):
    """Read ids, ordered feature columns, and labels from a model-ready export."""
    path = data_root / relative_path
    expected = manifest["files"][relative_path]
    if sha256_file(path) != expected["sha256"]:
        raise ValueError(f"Dataset differs from its recorded export. Rebuild it with export_data_stages.py: {path}")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        headers = next(csv.reader(stream))
        if headers != ["id", *manifest["model_columns"], "cardio"]:
            raise ValueError(f"Model column order does not match the manifest: {path}")
        rows = np.loadtxt(stream, delimiter=",", ndmin=2)
    if rows.shape != (expected["rows"], len(headers)):
        raise ValueError(f"Model-ready dataset has an unexpected shape: {path}")
    return rows[:, 0], rows[:, 1:-1].copy(), rows[:, -1].astype(int)
