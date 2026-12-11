"""Materialize separate model, privacy, and SHAP files from the saved study."""

import argparse
import csv
import json
from pathlib import Path

# Reuse the study runner's Python import path and NumPy configuration.
from run_experiments import PRESETS

import numpy as np

from data import encode, feature_column_names
from evaluate import auc
from model import sigmoid
from privacy import PRIVACY_LABELS
from shap_values import explain
from tabular import read_model_rows, write_table
from training.run_fit import write_fit


ROOT = Path(__file__).resolve().parent
FAMILY_DIRECTORIES = {"central": "centralized", "iid": "iid", "noniid": "noniid"}


def encode_examples(inputs):
    """Encode the same fictional profiles shown in the dashboard."""
    columns = dict(zip((field["id"] for field in inputs), np.array(list(PRESETS.values())).T, strict=True))
    columns["bmi"] = columns["weight"] / (columns["height"] / 100) ** 2
    return encode(columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Project with DATA exports and saved results/study.json.")
    args = parser.parse_args()
    export_saved_study(args.root)


def export_saved_study(project):
    """Export artifacts without fitting new weights or replacing study.json."""
    data_root = project / "DATA"
    results = project / "results"
    models = project / "models"
    shap_folder = results / "shap"
    study = json.loads((results / "study.json").read_text(encoding="utf-8"))
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    feature_names = feature_column_names()
    if manifest["raw_audit"]["sha256"] != study["audit"]["sha256"]:
        raise ValueError("The exported datasets and saved study must come from the same raw data.")
    if manifest["model_columns"] != feature_names:
        raise ValueError("The data feature schema does not match this project's model.")
    if manifest["split_seed"] != study["settings"]["split_seed"] or manifest["partition_seeds"] != study["seeds"]:
        raise ValueError("The data exports and saved study use different split or partition seeds.")

    record_ids, test_design, test_labels = read_model_rows(data_root, "partitions/test.csv", manifest)
    formatted_ids = [format(record_id, ".17g") for record_id in record_ids]
    _, validation_design, _ = read_model_rows(data_root, "partitions/validation.csv", manifest)
    reference = np.asarray(study["reference"])
    if not np.allclose(validation_design.mean(axis=0), reference, atol=1e-12, rtol=0):
        raise ValueError("The exported validation set does not reproduce the study's SHAP reference.")
    if len(test_labels) != study["audit"]["test"] or test_labels.sum() != study["audit"]["test_positive"]:
        raise ValueError("The exported test set does not match the saved study.")

    with (results / "test_metrics.csv").open(encoding="utf-8", newline="") as stream:
        historical_fits = {(row["condition"], int(row["seed"])): row for row in csv.DictReader(stream)}
    group_names = [group["id"] for group in study["groups"]]
    examples = encode_examples(study["inputs"])
    threshold = study["settings"]["threshold"]
    exemplar_seed = study["seeds"][0]
    model_index, dp_conditions = [], []
    global_rows, example_rows = [], []

    for condition in study["conditions"]:
        identifier, mode = condition["id"], condition["mode"]
        seed = None if mode == "central" else exemplar_seed
        name = "model.json" if mode == "central" else f"{identifier}.json"
        model_path = models / FAMILY_DIRECTORIES[mode] / name
        held_out_path = shap_folder / "held_out" / f"{identifier}.csv.gz"
        weights = np.asarray(condition["coefficients"])
        logits = test_design @ weights
        probabilities = sigmoid(logits)
        predicted = (probabilities >= threshold).astype(int)
        baseline, local_shap = explain(test_design, weights, reference)
        if not np.allclose(baseline + local_shap.sum(axis=1), logits, atol=1e-11):
            raise ValueError(f"SHAP does not reconstruct the saved model's logits: {identifier}")
        if not np.isclose(auc(test_labels, probabilities), condition["exemplar_auc"], rtol=0, atol=1e-12):
            raise ValueError(f"The exported test split does not reproduce the saved model's AUC: {identifier}")

        historical_row = historical_fits[identifier, exemplar_seed]
        scores = {key: float(historical_row[key]) for key in ("auc", "accuracy", "precision", "recall", "f1", "brier")}
        scores["confusion"] = condition["confusion"]
        write_fit(model_path, {
            "condition": identifier,
            "mode": mode,
            "partition_seed": seed,
            "origin": "saved_study_exemplar",
            "data_sha256": study["audit"]["sha256"],
            "feature_columns": feature_names,
            "feature_groups": study["groups"],
            "coefficients": condition["coefficients"],
            "reference_vector": study["reference"],
            "threshold": threshold,
            "privacy": condition["privacy"],
            "test_metrics": scores,
        })
        model_index.append({
            "condition": identifier,
            "mode": mode,
            "privacy_label": PRIVACY_LABELS[condition["epsilon"]],
            "model": model_path.relative_to(project).as_posix(),
            "held_out_shap": held_out_path.relative_to(project).as_posix(),
            "study_fit_count": condition["metrics"]["auc"]["n"],
        })
        dp_conditions.append({
            "condition": identifier,
            "mode": mode,
            "enabled": condition["privacy"] is not None,
            "privacy": condition["privacy"],
        })

        write_table(
            held_out_path,
            ["id", "cardio", "predicted_label", "score", "logit", "reference_logit",
             *(f"shap_{group}" for group in group_names)],
            zip(formatted_ids, test_labels, predicted, probabilities, logits,
                np.full(len(test_labels), baseline), *local_shap.T, strict=True),
        )

        aggregate_importance = condition["importance"]
        exemplar_importance = np.abs(local_shap).mean(axis=0)
        ranked = np.argsort(-np.asarray(aggregate_importance), kind="stable")
        for rank, index in enumerate(ranked, start=1):
            global_rows.append((identifier, group_names[index], rank, aggregate_importance[index],
                                exemplar_importance[index], condition["metrics"]["auc"]["n"]))

        example_logits = examples @ weights
        example_scores = sigmoid(example_logits)
        _, example_shap = explain(examples, weights, reference)
        for index, name in enumerate(PRESETS):
            for group, effect in zip(group_names, example_shap[index], strict=True):
                example_rows.append((identifier, name, group, effect, baseline, example_logits[index],
                                     example_scores[index], int(example_scores[index] >= threshold)))

    write_fit(models / "index.json", {"study": "results/study.json", "models": model_index})
    write_fit(results / "dp_settings.json", {
        "source": "results/study.json",
        "mechanism": "Per-example L2 clipping and Gaussian perturbation of the mean local gradient",
        "accountant": "zCDP with composition across local steps and conversion to (epsilon, delta)",
        "adjacency": "One replacement in a client of fixed size and membership",
        "sampling": "Full batch at every local step",
        "rounds": study["settings"]["rounds"],
        "local_steps_per_round": study["settings"]["local_steps"],
        "noise_std_formula": "multiplier * 2 * clip / client_row_count",
        "conditions": dp_conditions,
    })
    write_table(
        shap_folder / "global_importance.csv",
        ["condition", "group", "aggregate_rank", "study_mean_absolute_shap", "exemplar_mean_absolute_shap", "study_fit_count"],
        global_rows,
    )
    write_table(
        shap_folder / "example_contributions.csv",
        ["condition", "example", "group", "shap", "reference_logit", "logit", "score", "predicted_label"],
        example_rows,
    )
    agreement_metrics = ("top3", "spearman", "local_top3")
    write_table(
        shap_folder / "stability_summary.csv",
        ["kind", "left", "right", *(f"{metric}_{stat}" for metric in agreement_metrics for stat in ("mean", "sd", "n"))],
        (
            (row["kind"], row["left"], row["right"],
             *(row[metric][stat] for metric in agreement_metrics for stat in ("mean", "sd", "n")))
            for row in study["stability"]
        ),
    )
    print(f"Exported {len(model_index)} saved models, their SHAP results, and the study's DP settings.")


if __name__ == "__main__":
    main()
