"""Shared single-fit workflow for the three training entry points."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

# Import the benchmark first so its shared src modules and runtime are configured.
from run_experiments import SEEDS, condition_id

import numpy as np

from data import CLIENT_COUNT, feature_column_names
from evaluate import auc, classify
from model import CHECKPOINTS, L2, LEARNING_RATE, LOCAL_STEPS, ROUNDS, THRESHOLD
from model import privacy, sigmoid, train
from privacy import BUDGETS
from shap_values import explain
from tabular import read_model_rows


ROOT = Path(__file__).resolve().parents[1]


def fit_from_exports(data_root, mode, seed, epsilon):
    """Fit one model from its materialized data and score it on the shared test set."""
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["model_columns"] != feature_column_names():
        raise ValueError("The feature schema has changed. Re-run export_data_stages.py.")

    def read(relative_path):
        return read_model_rows(data_root, relative_path, manifest)

    train_ids, train_design, train_labels = read("partitions/train.csv")
    _, validation_design, validation_labels = read("partitions/validation.csv")
    _, test_design, test_labels = read("partitions/test.csv")
    if mode == "central":
        clients = [(train_design, train_labels)]
        client_files = ["partitions/train.csv"]
    else:
        extension = ".csv" if seed == SEEDS[0] else ".csv.gz"
        client_files = [
            f"partitions/{mode}/seed_{seed}/client_{client}{extension}"
            for client in range(1, CLIENT_COUNT + 1)
        ]
        assignments = [read(path) for path in client_files]
        client_ids = np.concatenate([row_ids for row_ids, _, _ in assignments])
        if not np.array_equal(np.sort(client_ids), np.sort(train_ids)):
            raise ValueError("Client datasets must partition the training split exactly once.")
        clients = [(design, labels) for _, design, labels in assignments]

    budget = privacy(epsilon) if epsilon is not None else None

    def validation_auc(weights):
        return auc(validation_labels, validation_design @ weights)

    weights, curve = train(clients, train_design.shape[1], budget["multiplier"] if budget else 0, validation_auc)
    logits = test_design @ weights
    probabilities = sigmoid(logits)
    reference = validation_design.mean(axis=0)
    reference_logit, contributions = explain(test_design, weights, reference)
    if not np.allclose(reference_logit + contributions.sum(axis=1), logits, atol=1e-11):
        raise ValueError("The SHAP values do not reconstruct the test logits.")

    return {
        "condition": "central" if mode == "central" else condition_id(mode, epsilon),
        "mode": mode,
        "partition_seed": seed,
        "data_sha256": manifest["raw_audit"]["sha256"],
        "feature_columns": manifest["model_columns"],
        "training_files": client_files,
        "coefficients": weights.tolist(),
        "reference_vector": reference.tolist(),
        "threshold": THRESHOLD,
        "privacy": budget,
        "training": {
            "rounds": ROUNDS,
            "local_steps": LOCAL_STEPS,
            "learning_rate": LEARNING_RATE,
            "l2": L2,
        },
        "test_metrics": classify(test_labels, probabilities),
        "validation_auc": [
            {"round": round_number, "auc": score}
            for round_number, score in zip(CHECKPOINTS, curve, strict=True)
        ],
        "mean_absolute_shap": np.abs(contributions).mean(axis=0).tolist(),
    }


def write_fit(path, fit):
    """Atomically replace the requested JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(path)


def main(mode):
    parser = argparse.ArgumentParser(description=f"Train one {mode} HeartSheild AI model from DATA exports.")
    parser.set_defaults(seed=None, epsilon=None)
    parser.add_argument("--data-root", type=Path, default=ROOT / "DATA")
    parser.add_argument("--output", type=Path, help="Write the trained model and test metrics to this JSON file.")
    if mode != "central":
        parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0], help="Select the client partition seed.")
        parser.add_argument("--epsilon", type=float, choices=BUDGETS[1:], help="Enable differential privacy at this budget.")
    args = parser.parse_args()
    fit = fit_from_exports(args.data_root, mode, args.seed, args.epsilon)
    suffix = "" if args.seed is None else f"-seed-{args.seed}"
    output = args.output or ROOT / "results" / "retrained" / f"{fit['condition']}{suffix}.json"
    write_fit(output, fit)
    print(f"Test ROC-AUC {fit['test_metrics']['auc']:.4f} | {output}")
