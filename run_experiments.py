"""Train all benchmark conditions and rebuild the offline study dashboard."""
import argparse
import csv
from dataclasses import dataclass
import itertools
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

# Small repeated matrix products are faster with one BLAS thread.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from data import BMI_RANGE, CLIENT_COUNT, CLIENT_SEEDS, GROUPS, INPUTS, RAW_DATA_RELATIVE_PATH
from data import SPLIT_SEED, load, partition, split
from evaluate import METRICS, auc, classify, compare, local_overlap, roc_points, summary
from model import CHECKPOINTS, L2, LEARNING_RATE, LOCAL_STEPS, ROUNDS, THRESHOLD
from model import privacy, sigmoid, train
from privacy import BUDGETS, CLIP, DELTA, PRIVACY_LABELS
from shap_values import explain


SEEDS = CLIENT_SEEDS
DEPLOYMENT = "iid-1"
EXPLANATION_SAMPLE_SIZE = 512
EXPLANATION_SAMPLE_SEED = 19
PRESETS = {
    "lower": [44, 1, 166, 64, 112, 72, 1, 1, 0, 0, 1],
    "higher": [61, 2, 174, 91, 153, 94, 3, 2, 0, 0, 0],
    "borderline": [55, 1, 164, 72, 127, 82, 2, 1, 0, 0, 1],
}


@dataclass
class FitEvidence:
    """The information kept for one trained model before aggregation."""

    metrics: dict
    validation_auc: list[float]
    global_shap: np.ndarray
    sampled_local_shap: np.ndarray
    coefficients: np.ndarray
    roc: list[list[float]]


def condition_id(mode, epsilon):
    """Build the stable IDs shared by result tables and the study report."""
    suffix = "off" if epsilon is None else format(epsilon, "g")
    return f"{mode}-{suffix}"


def write_csv(path, rows):
    """Write one results table using the field order of its first row."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dashboard_payload(report):
    """Select the saved parameters and results needed for offline inference."""
    inference = {key: report[key] for key in ("inputs", "groups", "reference", "bmi_range")}
    aliases = {}
    models = []
    for row in report["conditions"]:
        privacy_label = PRIVACY_LABELS[row["epsilon"]]
        identifier = row["mode"] + "-" + privacy_label.lower().replace(" ", "-")
        aliases[row["id"]] = identifier
        models.append({
            "id": identifier,
            "mode": row["mode"],
            "privacy_label": privacy_label,
            "weights": row["coefficients"],
            "importance": row["importance"],
            "metrics": {name: score["mean"] for name, score in row["metrics"].items()},
        })
    stability = [
        dict(kind=row["kind"], left=aliases[row["left"]], right=aliases[row["right"]],
             **{metric: row[metric]["mean"] for metric in ("top3", "spearman", "local_top3")})
        for row in report["stability"]
    ]
    inference.update(
        models=models,
        default=aliases[report["default"]],
        stability=stability,
        presets=PRESETS,
        threshold=report["settings"]["threshold"],
    )
    return inference


def prediction_graph_scores(report, models, data_path):
    """Score the same held-out profiles with every saved model."""
    if not data_path.is_file():
        return {}
    design, labels, audit = load(data_path)
    if audit["sha256"] != report["audit"]["sha256"]:
        return {}
    _, _, test_rows = split(labels)
    sample_size = min(24, len(test_rows))
    rng = np.random.default_rng(EXPLANATION_SAMPLE_SEED)
    sample = design[rng.choice(test_rows, sample_size, replace=False)]
    scores = {model["id"]: sigmoid(sample @ np.asarray(model["weights"])) for model in models}
    central_id = next(model["id"] for model in models if model["mode"] == "central")
    # Use one shared order for every series and omit inputs and labels from the page.
    order = np.argsort(scores[central_id], kind="stable")
    return {key: values[order].round(6).tolist() for key, values in scores.items()}


def build_dashboard(report, data_path=ROOT / RAW_DATA_RELATIVE_PATH):
    """Build the standalone dashboard and the GitHub Pages entry point."""
    directory = ROOT / "dashboard"
    template = (directory / "template.html").read_text(encoding="utf-8")
    css = (directory / "styles.css").read_text(encoding="utf-8")
    js = (directory / "app.js").read_text(encoding="utf-8")
    data = dashboard_payload(report)
    data["graph_scores"] = prediction_graph_scores(report, data["models"], data_path)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    page = template.replace("<!-- INLINE_CSS -->", css).replace("/* INLINE_DATA */", payload)
    page = page.replace("/* INLINE_JS */", js)
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    report_url = quote("Study Report and Evaluator Guide.pdf")
    local_page = page.replace("STUDY_REPORT_URL", f"docs/{report_url}")
    hosted_page = page.replace("STUDY_REPORT_URL", report_url)
    (ROOT / "Dashboard.html").write_text(local_page, encoding="utf-8")
    (docs / "index.html").write_text(hosted_page, encoding="utf-8")


def experiment(path):
    """Train all conditions and return their summaries and four CSV tables."""
    design, labels, audit = load(path)
    train_rows, validation_rows, test_rows = split(labels)
    train_design, train_labels = design[train_rows], labels[train_rows]
    validation_design, validation_labels = design[validation_rows], labels[validation_rows]
    test_design, test_labels = design[test_rows], labels[test_rows]
    reference = validation_design.mean(axis=0)
    sample_rng = np.random.default_rng(EXPLANATION_SAMPLE_SEED)
    explanation_rows = sample_rng.choice(len(test_design), EXPLANATION_SAMPLE_SIZE, replace=False)
    audit.update(
        train=len(train_rows),
        validation=len(validation_rows),
        test=len(test_rows),
        test_positive=int(test_labels.sum()),
    )
    conditions = [(mode, epsilon) for mode in ("iid", "noniid") for epsilon in BUDGETS]
    condition_results = []
    fits_by_condition = {}
    client_rows, metrics_rows, curve_rows = [], [], []

    def validate(weights):
        # AUC uses score order, so logits suffice for checkpoint evaluation.
        return auc(validation_labels, validation_design @ weights)

    def evaluate(condition, weights, curve, seed):
        """Score one fit against the common test split and record its evidence."""
        logits = test_design @ weights
        probabilities = sigmoid(logits)
        metrics = classify(test_labels, probabilities)
        reference_logit, local_shap = explain(test_design, weights, reference)
        assert np.allclose(reference_logit + local_shap.sum(axis=1), logits, atol=1e-11)
        metrics_rows.append(dict(
            condition=condition, seed=seed,
            **{metric: metrics[metric] for metric in METRICS},
            **metrics["confusion"],
        ))
        curve_rows.extend(
            dict(condition=condition, seed=seed, round=round_number, validation_auc=score)
            for round_number, score in zip(CHECKPOINTS, curve)
        )
        return FitEvidence(
            metrics=metrics,
            validation_auc=curve,
            global_shap=np.abs(local_shap).mean(axis=0),
            sampled_local_shap=local_shap[explanation_rows],
            coefficients=weights,
            roc=roc_points(test_labels, probabilities),
        )

    def save_condition(condition, mode, epsilon, budget, fits):
        """Keep aggregate results and select the first fit for browser prediction."""
        exemplar = fits[0]
        summaries = {metric: summary([fit.metrics[metric] for fit in fits]) for metric in METRICS}
        mean_importance = np.mean([fit.global_shap for fit in fits], axis=0)
        condition_results.append({
            "id": condition,
            "mode": mode,
            "epsilon": epsilon,
            "privacy": budget,
            "metrics": summaries,
            "importance": mean_importance.tolist(),
            "coefficients": exemplar.coefficients.tolist(),
            "curve": np.mean([fit.validation_auc for fit in fits], axis=0).tolist(),
            "roc": exemplar.roc,
            "confusion": exemplar.metrics["confusion"],
            "exemplar_auc": exemplar.metrics["auc"],
        })
        fits_by_condition[condition] = fits
        print(f"{condition:<14} AUC {summaries['auc']['mean']:.4f}", flush=True)

    weights, curve = train([(train_design, train_labels)], design.shape[1], 0, validate)
    save_condition("central", "central", None, None, [evaluate("central", weights, curve, SEEDS[0])])

    # Reuse the exact client assignments within a mode and seed for all budgets.
    client_partitions = {}
    for mode in ("iid", "noniid"):
        for seed in SEEDS:
            sites = partition(train_labels, seed, skew=(mode == "noniid"))
            assert np.array_equal(np.sort(np.concatenate(sites)), np.arange(len(train_labels)))
            client_partitions[mode, seed] = sites
            client_rows.extend(
                dict(
                    mode=mode, seed=seed, client=index, records=len(site),
                    positives=int(train_labels[site].sum()),
                    positive_rate=float(train_labels[site].mean()),
                )
                for index, site in enumerate(sites, 1)
            )

    for mode, epsilon in conditions:
        condition = condition_id(mode, epsilon)
        budget = privacy(epsilon) if epsilon is not None else None
        multiplier = budget["multiplier"] if budget else 0
        fits = []
        for seed in SEEDS:
            sites = client_partitions[mode, seed]
            clients = [(train_design[site], train_labels[site]) for site in sites]
            weights, curve = train(clients, design.shape[1], multiplier, validate)
            fits.append(evaluate(condition, weights, curve, seed))
        save_condition(condition, mode, epsilon, budget, fits)

    stability, stability_pairs = [], []

    def agreement(kind, left, right, pairs):
        """Compare paired fits on shared test records and summarize stability."""
        paired = []
        for first_index, second_index in pairs:
            first = fits_by_condition[left][first_index]
            second = fits_by_condition[right][second_index]
            scores = compare(first.global_shap, second.global_shap)
            scores["local_top3"] = local_overlap(first.sampled_local_shap, second.sampled_local_shap)
            paired.append(scores)
            stability_pairs.append(dict(
                kind=kind, left=left, right=right,
                first_seed=SEEDS[first_index], second_seed=SEEDS[second_index],
                **scores,
            ))
        stability.append(dict(kind=kind, left=left, right=right,
                              **{key: summary([score[key] for score in paired]) for key in paired[0]}))

    same_seed = [(index, index) for index in range(len(SEEDS))]
    repeat_pairs = list(itertools.combinations(range(len(SEEDS)), 2))
    for mode, epsilon in conditions:
        condition = condition_id(mode, epsilon)
        agreement("Repeat runs", condition, condition, repeat_pairs)
        if epsilon is not None:
            agreement("Privacy vs no DP", condition_id(mode, None), condition, same_seed)
        if mode == "iid":
            agreement("IID vs Non-IID", condition, condition_id("noniid", epsilon), same_seed)

    result = {
        "audit": audit,
        "inputs": INPUTS,
        "groups": GROUPS,
        "presets": PRESETS,
        "bmi_range": BMI_RANGE,
        "reference": reference.tolist(),
        "conditions": condition_results,
        "clients": client_rows,
        "stability": stability,
        "checkpoints": CHECKPOINTS,
        "seeds": SEEDS,
        "default": DEPLOYMENT,
        "settings": dict(
            clients=CLIENT_COUNT, rounds=ROUNDS, local_steps=LOCAL_STEPS,
            delta=DELTA, clip=CLIP, threshold=THRESHOLD, split_seed=SPLIT_SEED,
            learning_rate=LEARNING_RATE, l2=L2, local_shap_n=len(explanation_rows),
            numpy_version=np.__version__, total_runs=len(metrics_rows),
        ),
    }
    return result, metrics_rows, client_rows, curve_rows, stability_pairs


def main():
    """Run a full benchmark or rebuild the HTML from an existing snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / RAW_DATA_RELATIVE_PATH)
    parser.add_argument(
        "--dashboard-only", action="store_true",
        help="Build the standalone dashboard and GitHub Pages entry from saved results",
    )
    args = parser.parse_args()
    directory = ROOT / "results"
    if args.dashboard_only:
        build_dashboard(json.loads((directory / "study.json").read_text(encoding="utf-8")), args.data)
        return
    directory.mkdir(exist_ok=True)
    report, metrics, clients, curves, stability = experiment(args.data)
    for name, rows in [("test_metrics", metrics), ("clients", clients), ("validation_curves", curves),
                       ("stability_pairs", stability)]:
        write_csv(directory / f"{name}.csv", rows)
    (directory / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if all((ROOT / "dashboard" / name).exists() for name in ("template.html", "styles.css", "app.js")):
        build_dashboard(report, args.data)


if __name__ == "__main__":
    main()
