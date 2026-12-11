"""Compare logistic regression, a histogram forest, and histogram boosting."""

import argparse
import csv
from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data import CLIENT_SEEDS, GROUP_SLICES, RAW_DATA_RELATIVE_PATH, load, partition, split
from evaluate import METRICS, auc, classify, compare
from federated_trees import BIN_COUNT, TREE_COUNT, TREE_DEPTH, bin_design, fit_trees, grouped_tree_shap
from model import privacy, sigmoid, train
from privacy import BUDGETS, DELTA, PRIVACY_LABELS
from shap_values import explain


ALGORITHMS = ("logistic", "forest", "boosting")
MODES = ("iid", "noniid")


@dataclass
class Evidence:
    performance: dict
    global_importance: np.ndarray
    local_importance: np.ndarray


def evaluate(algorithm, client_rows, epsilon, seed, train_data, validation_data, test_data, sample):
    design, labels, binned = train_data
    validation_x, validation_y, validation_bins = validation_data
    test_x, test_y, test_bins = test_data
    if algorithm == "logistic":
        multiplier = privacy(epsilon)["multiplier"] if epsilon is not None else 0
        clients = [(design[rows], labels[rows]) for rows in client_rows]
        weights, _ = train(clients, design.shape[1], multiplier, lambda w: auc(validation_y, validation_x @ w))
        validation_scores = sigmoid(validation_x @ weights)
        raw = test_x @ weights
        scores = sigmoid(raw)
        reference, contributions = explain(test_x, weights, validation_x.mean(axis=0))
    else:
        clients = [(binned[rows], labels[rows]) for rows in client_rows]
        ensemble = fit_trees(clients, algorithm, epsilon, seed)
        validation_scores = ensemble.predict(validation_bins)
        raw = ensemble.raw(test_bins)
        scores = raw if ensemble.forest else sigmoid(raw)
        groups = np.empty(design.shape[1] - 1, dtype=int)
        for index, columns in enumerate(GROUP_SLICES.values()):
            groups[columns.start - 1:columns.stop - 1] = index
        reference, contributions = grouped_tree_shap(ensemble, test_bins, validation_bins, groups, len(GROUP_SLICES))
    np.testing.assert_allclose(reference + contributions.sum(axis=1), raw, rtol=1e-9, atol=1e-9)
    validation = classify(validation_y, validation_scores)
    test = classify(test_y, scores)
    metrics = {
        "validation_accuracy": validation["accuracy"],
        "validation_auc": validation["auc"],
        **{metric: test[metric] for metric in METRICS},
    }
    return Evidence(metrics, np.abs(contributions).mean(axis=0), contributions[sample])


def top_mask(values):
    """Choose up to three leading nonzero groups in each explanation."""
    magnitude = np.abs(values)
    leading = np.argsort(-magnitude, axis=-1, kind="stable")[..., :3]
    mask = np.zeros_like(magnitude, dtype=bool)
    np.put_along_axis(mask, leading, True, axis=-1)
    return mask & (magnitude > 1e-12)


def stable_overlap(left, right):
    left_top, right_top = top_mask(left), top_mask(right)
    denominator = np.maximum(left_top.sum(axis=-1), right_top.sum(axis=-1))
    comparable = denominator > 0
    if not np.any(comparable):
        return None, 0.0
    matches = (left_top & right_top).sum(axis=-1)
    overlap = np.asarray(matches)[comparable] / np.asarray(denominator)[comparable]
    return float(overlap.mean()), float(np.mean(comparable))


def mean_available(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_stability(algorithm, fits):
    def comparison(kind, left, right, pairs):
        global_top, rankings, local_top, coverage = [], [], [], []
        for first_index, second_index in pairs:
            first, second = fits[left][first_index], fits[right][second_index]
            global_top.append(stable_overlap(first.global_importance, second.global_importance)[0])
            rankings.append(compare(first.global_importance, second.global_importance)["spearman"])
            overlap, usable = stable_overlap(first.local_importance, second.local_importance)
            local_top.append(overlap)
            coverage.append(usable)
        return dict(
            algorithm=algorithm, comparison=kind, left_mode=left[0], left_privacy=PRIVACY_LABELS[left[1]],
            right_mode=right[0], right_privacy=PRIVACY_LABELS[right[1]],
            global_top3=mean_available(global_top), global_spearman=mean_available(rankings),
            local_top3=mean_available(local_top), local_comparison_coverage=mean_available(coverage),
            pairs=len(pairs),
        )

    for mode in MODES:
        for epsilon in BUDGETS:
            condition = (mode, epsilon)
            runs = list(fits[condition])
            pairs = list(itertools.combinations(runs, 2))
            different_runs = [(left, right) for left, right in pairs if left[0] != right[0]]
            if different_runs:
                yield comparison("Repeat runs", condition, condition, different_runs)
            if epsilon is not None:
                same_partition = [((seed, 0), (seed, repeat)) for seed, repeat in runs]
                yield comparison("Privacy vs no DP", (mode, None), condition, same_partition)
                fresh_noise = [(left, right) for left, right in pairs if left[0] == right[0]]
                if fresh_noise:
                    yield comparison("Same partition, fresh noise", condition, condition, fresh_noise)
            if mode == "iid":
                yield comparison("IID vs Non-IID", condition, ("noniid", epsilon), [(run, run) for run in runs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "algorithm_benchmark")
    parser.add_argument("--repeats", type=int, choices=range(1, len(CLIENT_SEEDS) + 1), default=len(CLIENT_SEEDS))
    parser.add_argument("--noise-repeats", type=int, choices=(1, 2, 3), default=3,
                        help="Independent Gaussian noise draws per private condition and partition.")
    args = parser.parse_args()
    seeds = CLIENT_SEEDS[:args.repeats]

    design, labels, audit = load(ROOT / RAW_DATA_RELATIVE_PATH)
    train_rows, validation_rows, test_rows = split(labels)
    binned = bin_design(design)
    train_data, validation_data, test_data = (
        (design[rows], labels[rows], binned[rows]) for rows in (train_rows, validation_rows, test_rows)
    )
    study = json.loads((ROOT / "results" / "study.json").read_text(encoding="utf-8"))
    assert audit["sha256"] == study["audit"]["sha256"]
    assert [len(rows) for rows in (train_rows, validation_rows, test_rows)] == [
        study["audit"][key] for key in ("train", "validation", "test")
    ]
    sample = np.random.default_rng(19).choice(len(test_rows), 512, replace=False)
    partitions = {
        mode: [partition(train_data[1], seed, skew=mode == "noniid") for seed in seeds] for mode in MODES
    }
    per_fit, performance, stability = [], [], []
    for algorithm in ALGORITHMS:
        fits = {}
        for mode, epsilon in [("central", None), *itertools.product(MODES, BUDGETS)]:
            client_parts = [[np.arange(len(train_rows))]] if mode == "central" else partitions[mode]
            condition_fits = {}
            for seed, clients in zip(seeds, client_parts):
                for repeat in range(1 if epsilon is None else args.noise_repeats):
                    fit = evaluate(algorithm, clients, epsilon, seed, train_data, validation_data, test_data, sample)
                    condition_fits[seed, repeat] = fit
                    per_fit.append(dict(algorithm=algorithm, mode=mode, privacy=PRIVACY_LABELS[epsilon],
                                        seed=seed, noise_repeat=repeat + 1, **fit.performance))
            fits[mode, epsilon] = condition_fits
            metrics = next(iter(condition_fits.values())).performance
            means = {name: mean_available([fit.performance[name] for fit in condition_fits.values()]) for name in metrics}
            performance.append(dict(algorithm=algorithm, mode=mode, privacy=PRIVACY_LABELS[epsilon], fits=len(condition_fits), **means))
            print(f"{algorithm:9s} {mode:8s} {PRIVACY_LABELS[epsilon]:16s} "
                  f"validation {means['validation_accuracy']:.3%}  test {means['accuracy']:.3%}", flush=True)
        stability.extend(summarize_stability(algorithm, fits))

    ranking = []
    for algorithm in ALGORITHMS:
        conditions = [row for row in performance if row["algorithm"] == algorithm and row["mode"] != "central"]
        ranking.append(dict(
            algorithm=algorithm,
            mean_validation_accuracy=mean_available([row["validation_accuracy"] for row in conditions]),
            mean_test_accuracy=mean_available([row["accuracy"] for row in conditions]),
        ))
    ranking.sort(key=lambda row: -row["mean_validation_accuracy"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "per_fit.csv", per_fit)
    write_table(args.output / "performance.csv", performance)
    write_table(args.output / "shap_stability.csv", stability)
    (args.output / "ranking.json").write_text(json.dumps({
        "selection": "Highest mean validation accuracy across the ten federated conditions, weighted equally",
        "winner": ranking[0]["algorithm"],
        "ranking": ranking,
        "partition_seeds": list(seeds),
        "noise_repeats_per_private_fit": args.noise_repeats,
        "rows": {"train": len(train_rows), "validation": len(validation_rows), "test": len(test_rows)},
        "data_sha256": audit["sha256"],
        "privacy": {"epsilon": list(BUDGETS), "delta": DELTA},
        "trees": {"count": TREE_COUNT, "depth": TREE_DEPTH, "bins": BIN_COUNT},
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ranking, indent=2))


if __name__ == "__main__":
    main()
