"""Evaluate an MLP alongside the three existing benchmark candidates."""

import argparse
import csv
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

from benchmark_algorithms import Evidence, MODES, ROOT, mean_available, summarize_stability, write_table

import numpy as np

from data import CLIENT_SEEDS, GROUP_SLICES, RAW_DATA_RELATIVE_PATH, load, partition, split
from evaluate import METRICS, classify
from mlp import MLPConfig, fit_mlp, permutation_shap
from privacy import BUDGETS, DELTA, PRIVACY_LABELS


REFERENCE = ROOT / "results" / "algorithm_benchmark"
SHAP_PATH_PAIRS = 32


def choose_configuration(partitions, validation_x, validation_y):
    """Choose network width and learning rate on no-added-privacy validation fits."""
    trials = []
    for width, rate in product((8, 16), (0.6, 1.5)):
        config = MLPConfig(width, rate)
        by_mode = {}
        for mode in MODES:
            scores = []
            for clients in partitions[mode]:
                model = fit_mlp(clients, config, epsilon=None)
                scores.append(classify(validation_y, model.predict(validation_x))["accuracy"])
            by_mode[mode] = float(np.mean(scores))
        mean_accuracy = float(np.mean(list(by_mode.values())))
        print(f"MLP tuning width {width:2d}, rate {rate:.1f}: validation accuracy {mean_accuracy:.3%}", flush=True)
        trials.append(dict(**asdict(config), **by_mode, mean_validation_accuracy=mean_accuracy))
    best = max(trials, key=lambda trial: trial["mean_validation_accuracy"])
    return MLPConfig(best["width"], best["learning_rate"]), trials


def evaluate(model, validation_x, validation_y, test_x, test_y, sample):
    validation = classify(validation_y, model.predict(validation_x))
    test = classify(test_y, model.predict(test_x))
    profiles = test_x[sample]
    reference, local_shap = permutation_shap(
        model, profiles, validation_x, tuple(GROUP_SLICES.values()), paths=SHAP_PATH_PAIRS
    )
    np.testing.assert_allclose(reference + local_shap.sum(axis=1), model.raw(profiles), atol=1e-9, rtol=1e-9)
    return Evidence(
        dict(validation_accuracy=validation["accuracy"], validation_auc=validation["auc"],
             **{key: test[key] for key in METRICS}),
        np.abs(local_shap).mean(axis=0),
        local_shap,
    )


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rank_candidates(performance):
    rankings = []
    for algorithm in dict.fromkeys(row["algorithm"] for row in performance):
        federated = [row for row in performance if row["algorithm"] == algorithm and row["mode"] != "central"]
        private = [row for row in federated if row["privacy"] != "No added privacy"]
        assert len(federated) == 10 and len(private) == 8
        rankings.append(dict(
            algorithm=algorithm,
            mean_validation_accuracy=mean_available([float(row["validation_accuracy"]) for row in federated]),
            mean_test_accuracy=mean_available([float(row["accuracy"]) for row in federated]),
            mean_private_test_accuracy=mean_available([float(row["accuracy"]) for row in private]),
        ))
    return sorted(rankings, key=lambda row: -row["mean_validation_accuracy"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "mlp_benchmark")
    args = parser.parse_args()
    original = json.loads((REFERENCE / "ranking.json").read_text(encoding="utf-8"))
    assert original["partition_seeds"] == list(CLIENT_SEEDS)
    assert original["privacy"] == {"epsilon": list(BUDGETS), "delta": DELTA}
    noise_repeats = original["noise_repeats_per_private_fit"]

    design, labels, audit = load(ROOT / RAW_DATA_RELATIVE_PATH)
    assert audit["sha256"] == original["data_sha256"]
    train_rows, validation_rows, test_rows = split(labels)
    train_x, validation_x, test_x = (design[rows] for rows in (train_rows, validation_rows, test_rows))
    train_y, validation_y, test_y = (labels[rows] for rows in (train_rows, validation_rows, test_rows))
    sizes = {"train": len(train_y), "validation": len(validation_y), "test": len(test_y)}
    assert sizes == original["rows"]
    sample = np.random.default_rng(19).choice(len(test_rows), 512, replace=False)
    partitions = {
        mode: [
            [(train_x[rows], train_y[rows]) for rows in partition(train_y, seed, skew=mode == "noniid")]
            for seed in CLIENT_SEEDS
        ]
        for mode in MODES
    }
    config, trials = choose_configuration(partitions, validation_x, validation_y)
    print(f"Selected MLP: {config.width} hidden units, learning rate {config.learning_rate}", flush=True)

    per_fit, performance, fits = [], [], {}
    for mode, epsilon in [("central", None), *product(MODES, BUDGETS)]:
        parties = [[(train_x, train_y)]] if mode == "central" else partitions[mode]
        evidence = {}
        for seed, clients in zip(CLIENT_SEEDS, parties):
            for repeat in range(1 if epsilon is None else noise_repeats):
                model = fit_mlp(clients, config, epsilon)
                result = evaluate(model, validation_x, validation_y, test_x, test_y, sample)
                evidence[seed, repeat] = result
                per_fit.append(dict(algorithm="mlp", mode=mode, privacy=PRIVACY_LABELS[epsilon],
                                    seed=seed, noise_repeat=repeat + 1, **result.performance))
        fits[mode, epsilon] = evidence
        metrics = next(iter(evidence.values())).performance
        means = {name: mean_available([fit.performance[name] for fit in evidence.values()]) for name in metrics}
        performance.append(dict(algorithm="mlp", mode=mode, privacy=PRIVACY_LABELS[epsilon], fits=len(evidence), **means))
        print(f"MLP {mode:8s} {PRIVACY_LABELS[epsilon]:16s} "
              f"validation {means['validation_accuracy']:.3%}  test {means['accuracy']:.3%}", flush=True)

    stability = list(summarize_stability("mlp", fits))
    combined_performance = read_table(REFERENCE / "performance.csv") + performance
    rankings = rank_candidates(combined_performance)
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "tuning.csv", trials)
    write_table(args.output / "mlp_per_fit.csv", per_fit)
    write_table(args.output / "performance.csv", combined_performance)
    write_table(args.output / "mlp_shap_stability.csv", stability)
    (args.output / "ranking.json").write_text(json.dumps({
        "selection": original["selection"],
        "winner": rankings[0]["algorithm"],
        "ranking": rankings,
        "selected_mlp": asdict(config),
        "rows": sizes,
        "data_sha256": audit["sha256"],
        "partition_seeds": list(CLIENT_SEEDS),
        "privacy": original["privacy"],
        "noise_repeats_per_private_fit": noise_repeats,
        "shap_profile_count": len(sample),
        "shap_forward_reverse_pairs": SHAP_PATH_PAIRS,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rankings, indent=2))


if __name__ == "__main__":
    main()
