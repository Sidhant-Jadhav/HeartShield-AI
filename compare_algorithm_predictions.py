"""Measure label disagreement between matched federated classifier fits."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

from benchmark_algorithms import ALGORITHMS, MODES, ROOT, write_table

import numpy as np

from data import CLIENT_SEEDS, RAW_DATA_RELATIVE_PATH, load, partition, split
from federated_trees import bin_design, fit_trees
from mlp import MLPConfig, fit_mlp
from model import THRESHOLD, privacy, sigmoid, train
from privacy import BUDGETS, PRIVACY_LABELS
from run_experiments import dashboard_payload


def compare_pair(left, right, scores, threshold):
    """Compare paired probability scores and the final labels from one cutoff."""
    left_scores, right_scores = scores[left], scores[right]
    differing = int(np.count_nonzero((left_scores >= threshold) != (right_scores >= threshold)))
    count = len(left_scores)
    correlation = float(np.corrcoef(left_scores, right_scores)[0, 1]) if np.ptp(left_scores) and np.ptp(right_scores) else None
    return dict(
        left=left, right=right, differing=differing, test_records=count,
        disagreement=differing / count, score_correlation=correlation,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "mlp_benchmark" / "prediction_disagreement.csv")
    args = parser.parse_args()
    benchmark = json.loads((ROOT / "results" / "mlp_benchmark" / "ranking.json").read_text(encoding="utf-8"))
    config = MLPConfig(**benchmark["selected_mlp"])
    design, labels, audit = load(ROOT / RAW_DATA_RELATIVE_PATH)
    assert audit["sha256"] == benchmark["data_sha256"]
    train_rows, validation_rows, test_rows = split(labels)
    assert benchmark["rows"] == {"train": len(train_rows), "validation": len(validation_rows), "test": len(test_rows)}
    train_x, train_y = design[train_rows], labels[train_rows]
    test_x = design[test_rows]
    binned_train, binned_test = bin_design(train_x), bin_design(test_x)
    seed = CLIENT_SEEDS[0]
    partitions = {mode: partition(train_y, seed, skew=mode == "noniid") for mode in MODES}

    comparisons = []
    for mode, epsilon in product(MODES, BUDGETS):
        sites = partitions[mode]
        clients = [(train_x[rows], train_y[rows]) for rows in sites]
        histogram_clients = [(binned_train[rows], train_y[rows]) for rows in sites]
        multiplier = privacy(epsilon)["multiplier"] if epsilon is not None else 0
        weights, _ = train(clients, train_x.shape[1], multiplier, lambda _: 0.0)
        scores = {"logistic": sigmoid(test_x @ weights)}
        for algorithm in ALGORITHMS:
            if algorithm != "logistic":
                scores[algorithm] = fit_trees(histogram_clients, algorithm, epsilon, seed).predict(binned_test)
        scores["mlp"] = fit_mlp(clients, config, epsilon).predict(test_x)
        for left, right in combinations(scores, 2):
            comparisons.append(dict(
                mode=mode, privacy=PRIVACY_LABELS[epsilon],
                **compare_pair(left, right, scores, THRESHOLD), partition_seed=seed,
            ))
        print(f"Compared four sets of predictions for {mode} · {PRIVACY_LABELS[epsilon]}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_table(args.output, comparisons)
    study = json.loads((ROOT / "results" / "study.json").read_text(encoding="utf-8"))
    assert study["audit"]["sha256"] == audit["sha256"]
    saved = dashboard_payload(study)
    variants = {
        model["id"]: sigmoid(test_x @ np.array(model["weights"]))
        for model in saved["models"]
    }
    write_table(args.output.with_name("variant_prediction_comparison.csv"), [
        compare_pair(left, right, variants, saved["threshold"])
        for left, right in combinations(variants, 2)
    ])


if __name__ == "__main__":
    main()
