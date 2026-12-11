"""Render the three README figures from the saved study and dashboard."""

import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
FIGURES = Path(__file__).resolve().parent / "figures"
GREEN = "#246757"
BLUE = "#365d9a"
COPPER = "#a84e32"
INK = "#20352e"
MUTED = "#526761"
GRID = "#e2ebe6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.9,
    "legend.frameon": False,
})


def read_json(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def save(figure, filename):
    figure.savefig(FIGURES / filename, dpi=175, facecolor="white")
    plt.close(figure)


def privacy_tradeoff():
    study = read_json("results/study.json")
    conditions = {row["id"]: row for row in study["conditions"]}
    stability = {
        row["left"]: row["local_top3"]["mean"]
        for row in study["stability"] if row["kind"] == "Repeat runs"
    }
    levels = ("off", "4", "1", "0.25", "0.05")
    labels = ("No added\nprivacy", "Light", "Moderate", "Strong", "Strongest")
    figure, (accuracy_axis, shap_axis) = plt.subplots(1, 2, figsize=(11, 4.35), layout="constrained")
    figure.suptitle("Privacy, prediction accuracy and explanation stability", fontsize=17, fontweight="bold")
    for mode, name, color, marker in [("iid", "IID federated", GREEN, "o"), ("noniid", "Non-IID federated", BLUE, "s")]:
        ids = [f"{mode}-{level}" for level in levels]
        accuracy_axis.plot(labels, [conditions[key]["metrics"]["accuracy"]["mean"] for key in ids],
                           label=name, marker=marker, color=color, linewidth=2.2)
        shap_axis.plot(labels, [stability[key] for key in ids], marker=marker, color=color, linewidth=2.2)
    accuracy_axis.axhline(conditions["central"]["metrics"]["accuracy"]["mean"], color=MUTED,
                         linestyle="--", linewidth=1.4, label="Centralized accuracy")
    for axis, title, ylabel, limits in [
        (accuracy_axis, "Held-out accuracy", "Correct predictions", (.55, .76)),
        (shap_axis, "SHAP stability across runs", "Top-three input overlap per profile", (.45, 1.04)),
    ]:
        axis.set_title(title, loc="left", fontweight="bold", pad=11)
        axis.set_ylabel(ylabel)
        axis.set_ylim(*limits)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y")
        axis.set_axisbelow(True)
    accuracy_axis.set_yticks([.55, .60, .65, .70, .75])
    handles, names = accuracy_axis.get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncol=3)
    save(figure, "privacy_tradeoff.png")


def classifier_selection():
    benchmark = read_json("results/mlp_benchmark/ranking.json")
    names = {
        "logistic": "Logistic regression", "mlp": "Multilayer perceptron",
        "boosting": "Gradient boosting", "forest": "Random forest",
    }
    figure, axis = plt.subplots(figsize=(10, 3.8), layout="constrained")
    figure.suptitle("Classifier selection across ten federated settings", fontsize=17, fontweight="bold")
    positions = []
    labels = []
    for index, row in enumerate(benchmark["ranking"]):
        validation = row["mean_validation_accuracy"]
        test = row["mean_test_accuracy"]
        axis.plot([test, validation], [index, index], color=GRID, linewidth=2.5)
        axis.scatter(validation, index, color=GREEN, s=72, label="Validation accuracy" if index == 0 else None, zorder=3)
        axis.scatter(test, index, color=COPPER, marker="D", s=47, label="Held-out accuracy" if index == 0 else None, zorder=3)
        axis.annotate(f"{validation:.2%}", (validation, index), xytext=(6, 7), textcoords="offset points", fontsize=9)
        axis.annotate(f"{test:.2%}", (test, index), xytext=(-6, 7), textcoords="offset points", ha="right", fontsize=9)
        positions.append(index)
        labels.append(names[row["algorithm"]])
    axis.set(yticks=positions, yticklabels=labels, xlim=(.690, .711), ylim=(3.5, -.58))
    axis.set_xticks([.690, .695, .700, .705, .710])
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    axis.grid(axis="x")
    axis.set_axisbelow(True)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2)
    save(figure, "classifier_selection.png")


def prediction_profiles():
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    payload = re.search(r'<script id="prediction-data" type="application/json">(.*?)</script>', html, re.S)
    scores = json.loads(payload[1])["graph_scores"]
    profiles = list(range(1, len(scores["central-no-added-privacy"]) + 1))
    figure, axis = plt.subplots(figsize=(10, 3.85), layout="constrained")
    figure.suptitle("Saved-model predictions on the same test profiles", fontsize=17, fontweight="bold")
    series = [
        ("central-no-added-privacy", "Centralized baseline", GREEN, "-", "o"),
        ("iid-moderate", "Federated IID with moderate privacy", BLUE, "--", "s"),
        ("noniid-strongest", "Federated Non-IID with strongest privacy", COPPER, ":", "^"),
    ]
    for key, label, color, style, marker in series:
        axis.plot(profiles, scores[key], label=label, color=color, linestyle=style, marker=marker,
                  markersize=3.3, linewidth=2)
    axis.set(xlabel="Held-out profile ordered by the centralized score",
             ylabel="Predicted chance", ylim=(0, 1.05), xlim=(1, profiles[-1]))
    axis.set_xticks([1, 5, 9, 13, 17, 21, profiles[-1]])
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.grid(axis="y")
    axis.set_axisbelow(True)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8.6)
    save(figure, "prediction_profiles.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    privacy_tradeoff()
    classifier_selection()
    prediction_profiles()
