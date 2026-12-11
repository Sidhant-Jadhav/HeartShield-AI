"""Generate vector figures for the IEEE study report from saved results."""

import csv
import json
from pathlib import Path
import re
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
FIGURES = HERE / "figures"
GREEN, BLUE, COPPER, INK, MUTED, GRID = (
    "#206653", "#345d9c", "#a34b33", "#182d27", "#49635b", "#dce7e0"
)
WIDE = 7.1
COLUMN = 3.45
BUDGETS = ("off", "4", "1", "0.25", "0.05")
LEVELS = ("No DP", "Light", "Moderate", "Strong", "Strongest")
NAMES = {"central": "Centralized", "iid-1": "IID, moderate", "noniid-1": "Non-IID, moderate",
         "noniid-0.05": "Non-IID, strongest"}
GROUP_NAMES = {
    "age": "Age", "gender": "Gender", "bmi": "BMI", "ap_hi": "Systolic BP", "ap_lo": "Diastolic BP",
    "cholesterol": "Cholesterol", "gluc": "Glucose", "smoke": "Smoking", "alco": "Alcohol", "active": "Activity",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 7.5, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "text.color": INK, "axes.labelcolor": INK,
    "grid.color": GRID, "legend.frameon": False, "legend.fontsize": 7, "pdf.fonttype": 42,
})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


STUDY = read_json(RESULTS / "study.json")
CONDITIONS = {row["id"]: row for row in STUDY["conditions"]}


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=.045)
    plt.close(figure)


def grid(axis, direction="y"):
    axis.grid(axis=direction, alpha=.85)
    axis.set_axisbelow(True)


def privacy_ticks(axis, labels=LEVELS):
    axis.set_xticks(range(len(labels)), labels)


def legend_below(figure, axis, columns):
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=columns)


def diagram_box(axis, x, y, label, light=True, fontsize=8, padding=.4):
    axis.text(x, y, label, ha="center", va="center", linespacing=1.25, fontsize=fontsize,
              bbox=dict(boxstyle=f"round,pad={padding}", fc="#edf5ef" if light else "#e5ecf6", ec="#a5b7ac"))


def arrow(axis, start, stop):
    axis.annotate("", xy=stop, xytext=start,
                  arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.05, shrinkA=0, shrinkB=0))


def workflow():
    figure, axis = plt.subplots(figsize=(WIDE, 1.45))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    for x, label in [(.08, "Raw CSV\n70,000 rows"), (.32, "Validate and encode\n68,581 clean rows"),
                     (.57, "Fixed stratified\nsplit")]:
        diagram_box(axis, x, .5, label)
    for y, label in [(.84, "Train  48,006\nCentralized or five clients"),
                     (.5, "Validation  6,858\nMonitoring and reference"),
                     (.16, "Test  13,717\nCommon evaluation")]:
        diagram_box(axis, .87, y, label, light=False)
    arrow(axis, (.162, .5), (.212, .5))
    arrow(axis, (.43, .5), (.493, .5))
    for y in (.84, .5, .16):
        arrow(axis, (.65, .5), (.738, y))
    save(figure, "workflow")


def federated_round():
    figure, axis = plt.subplots(figsize=(COLUMN, 2.05))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    diagram_box(axis, .5, .9, "Server distributes shared weights")
    arrow(axis, (.5, .813), (.5, .74))
    positions = [.15, .325, .5, .675, .85]
    axis.plot([.15, .85], [.74, .74], color=MUTED, linewidth=1.0)
    for client, x in enumerate(positions, 1):
        arrow(axis, (x, .74), (x, .652))
        diagram_box(axis, x, .59, f"Client {client}", light=False, fontsize=7.1, padding=.3)
        arrow(axis, (x, .525), (x, .437))
    axis.plot([.15, .85], [.437, .437], color=MUTED, linewidth=1.0)
    axis.text(.5, .339, "Local updates with optional clipping and noise", ha="center", va="center", fontsize=7.1)
    arrow(axis, (.5, .272), (.5, .19))
    diagram_box(axis, .5, .11, "Server averages returned weights by client size")
    save(figure, "federated_round")


def client_profiles():
    rows = [row for row in read_csv(RESULTS / "clients.csv") if row["seed"] == "11"]
    figure, axis = plt.subplots(figsize=(COLUMN, 1.92), layout="constrained")
    clients = np.arange(1, 6)
    for mode, name, offset, color, hatch in [
        ("iid", "IID", -.18, GREEN, ""), ("noniid", "Non-IID", .18, BLUE, "//")
    ]:
        proportions = [float(row["positive_rate"]) for row in rows if row["mode"] == mode]
        axis.bar(clients + offset, proportions, width=.34, color=color, edgecolor=color, hatch=hatch, label=name)
    axis.set(xlabel="Client", ylabel="Positive label share", ylim=(0, 1), xticks=clients)
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    grid(axis)
    axis.legend(loc="upper left", ncol=2)
    save(figure, "client_profiles")


def test_metrics():
    figure, axes = plt.subplots(2, 3, figsize=(WIDE, 3.37), sharex=True, layout="constrained")
    metrics = [("accuracy", "Accuracy"), ("auc", "ROC-AUC"), ("precision", "Precision"),
               ("recall", "Recall"), ("f1", "F1"), ("brier", "Brier score (lower is better)")]
    for index, (axis, (key, title)) in enumerate(zip(axes.flat, metrics)):
        for mode, label, color, marker in [
            ("iid", "IID", GREEN, "o"), ("noniid", "Non-IID", BLUE, "s")
        ]:
            values = [CONDITIONS[f"{mode}-{budget}"]["metrics"][key]["mean"] for budget in BUDGETS]
            axis.plot(range(5), values, marker=marker, color=color, label=label, linewidth=1.45, markersize=3.3)
        axis.axhline(CONDITIONS["central"]["metrics"][key]["mean"], linestyle="--", color=MUTED, lw=1,
                     label="Centralized")
        axis.set_title(f"({chr(97 + index)}) {title}", loc="left", fontweight="bold")
        privacy_ticks(axis, ("None", "Light", "Mod.", "Strong", "Max."))
        grid(axis)
    legend_below(figure, axes[0, 0], 3)
    save(figure, "test_metrics")


def discrimination_curves():
    figure, (validation, roc) = plt.subplots(1, 2, figsize=(WIDE, 2.35), layout="constrained")
    for key, color, line in [("central", INK, "--"), ("iid-1", GREEN, "-"), ("noniid-1", BLUE, "-."),
                             ("noniid-0.05", COPPER, ":")]:
        model = CONDITIONS[key]
        validation.plot(STUDY["checkpoints"], model["curve"], line, color=color, label=NAMES[key], lw=1.6)
        x, y = zip(*model["roc"])
        roc.plot(x, y, line, color=color, lw=1.6)
    roc.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=.8)
    validation.set(title="(a) Validation ranking across rounds", xlabel="Round", ylabel="Validation ROC-AUC",
                   xlim=(0, 36), ylim=(.49, .83))
    roc.set(title="(b) Held-out ROC of representative fits", xlabel="False positive rate",
            ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    for axis in (validation, roc):
        grid(axis)
    legend_below(figure, validation, 4)
    save(figure, "discrimination_curves")


def confusion_matrices():
    figure, axes = plt.subplots(1, 3, figsize=(WIDE, 1.93), layout="constrained")
    for axis, key in zip(axes, ("central", "iid-1", "noniid-0.05")):
        counts = CONDITIONS[key]["confusion"]
        array = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
        axis.imshow(array, cmap="Greens", vmin=0, vmax=7000)
        for (row, column), value in np.ndenumerate(array):
            axis.text(column, row, f"{value:,}", ha="center", va="center",
                      color="white" if value > 4200 else INK, fontsize=9, fontweight="bold")
        axis.set(title=NAMES[key], xticks=[0, 1], yticks=[0, 1],
                 xticklabels=["Without", "With"], yticklabels=["Without", "With"], xlabel="Predicted label")
    axes[0].set_ylabel("Recorded label")
    save(figure, "confusion_matrices")


def shap_values():
    models = ("central", "iid-1")
    figure, (global_axis, local_axis) = plt.subplots(1, 2, figsize=(WIDE, 2.8), layout="constrained")
    globals_by_model = {key: {} for key in models}
    for row in read_csv(RESULTS / "shap/global_importance.csv"):
        if row["condition"] in models:
            globals_by_model[row["condition"]][row["group"]] = float(row["study_mean_absolute_shap"])
    ordered = sorted(GROUP_NAMES, key=globals_by_model["central"].get, reverse=True)
    positions = np.arange(len(ordered))
    for key, offset, color in [("central", -.18, GREEN), ("iid-1", .18, BLUE)]:
        global_axis.barh(positions + offset, [globals_by_model[key][group] for group in ordered],
                         height=.34, color=color, label=NAMES[key])
    local = {
        row["group"]: float(row["shap"]) for row in read_csv(RESULTS / "shap/example_contributions.csv")
        if row["condition"] == "central" and row["example"] == "borderline"
    }
    local_order = sorted(local, key=lambda group: -abs(local[group]))
    local_values = [local[group] for group in local_order]
    local_axis.barh(positions, local_values, height=.58,
                    color=[COPPER if value > 0 else BLUE for value in local_values])
    local_axis.axvline(0, color=MUTED, lw=.8)
    global_axis.set(title="(a) Global importance on test records", xlabel="Mean absolute SHAP",
                    yticks=positions, yticklabels=[GROUP_NAMES[group] for group in ordered])
    local_axis.set(title="(b) Centralized borderline example", xlabel="Signed SHAP (log-odds)",
                   yticks=positions, yticklabels=[GROUP_NAMES[group] for group in local_order])
    for axis in (global_axis, local_axis):
        axis.invert_yaxis()
        grid(axis, "x")
    legend_below(figure, global_axis, 2)
    save(figure, "shap_values")


def shap_stability():
    evidence = {(row["kind"], row["left"], row["right"]): row for row in STUDY["stability"]}
    figure, axes = plt.subplots(1, 3, figsize=(WIDE, 2.08), layout="constrained")
    for mode, color, marker in [("iid", GREEN, "o"), ("noniid", BLUE, "s")]:
        ids = [f"{mode}-{budget}" for budget in BUDGETS]
        repeated = [evidence["Repeat runs", key, key]["local_top3"]["mean"] for key in ids]
        changes = [evidence["Privacy vs no DP", ids[0], key]["local_top3"]["mean"] for key in ids[1:]]
        axes[0].plot(range(5), repeated, color=color, marker=marker, label=mode.upper(), ms=3.1)
        axes[1].plot(range(1, 5), changes, color=color, marker=marker, ms=3.1)
    paired = [evidence["IID vs Non-IID", f"iid-{budget}", f"noniid-{budget}"] for budget in BUDGETS]
    for key, label, color, marker in [("local_top3", "Per profile", GREEN, "o"), ("top3", "Global", COPPER, "^")]:
        axes[2].plot(range(5), [row[key]["mean"] for row in paired], color=color, marker=marker, label=label, ms=3.1)
    for axis, title in zip(axes, ("(a) Repeat fits", "(b) Privacy vs. no DP", "(c) IID vs. Non-IID")):
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_ylim(.30, 1.06)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        privacy_ticks(axis, ("None", "Light", "Mod.", "Strong", "Max."))
        grid(axis)
    axes[0].set_ylabel("Top-three overlap")
    axes[0].legend(loc="lower left")
    axes[2].legend(loc="lower left")
    save(figure, "shap_stability")


def classifier_selection():
    rows = read_json(RESULTS / "mlp_benchmark/ranking.json")["ranking"]
    names = {"logistic": "Logistic regression", "mlp": "MLP", "boosting": "Gradient boosting", "forest": "Random forest"}
    figure, axis = plt.subplots(figsize=(COLUMN, 1.96), layout="constrained")
    for index, row in enumerate(rows):
        valid, test = row["mean_validation_accuracy"], row["mean_test_accuracy"]
        axis.plot([test, valid], [index, index], color=GRID, linewidth=2)
        axis.scatter(valid, index, color=GREEN, s=29, label="Validation" if index == 0 else None, zorder=3)
        axis.scatter(test, index, color=COPPER, marker="D", s=23, label="Held-out test" if index == 0 else None, zorder=3)
    axis.set(yticks=range(4), yticklabels=[names[row["algorithm"]] for row in rows],
             ylim=(3.5, -.5), xlim=(.690, .711))
    axis.set_xticks([.690,.695,.700,.705,.710])
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    grid(axis, "x")
    legend_below(figure, axis, 2)
    save(figure, "classifier_selection")


def paired_predictions():
    rows = read_csv(RESULTS / "mlp_benchmark/prediction_disagreement.csv")
    keys = ("logistic", "mlp", "boosting", "forest")
    names = ("Logistic", "MLP", "Boosting", "Forest")
    figure, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.9), layout="constrained")
    for axis, name in zip(axes, ("Label agreement", "Score correlation")):
        matrix = np.full((4, 4), np.nan)
        for left, first in enumerate(keys):
            for right, second in enumerate(keys):
                if left >= right:
                    continue
                matched = [row for row in rows if {row["left"], row["right"]} == {first, second}]
                metric = "disagreement" if name == "Label agreement" else "score_correlation"
                average = mean(float(row[metric]) for row in matched if row[metric])
                value = 1 - average if metric == "disagreement" else average
                matrix[left, right] = value
        axis.imshow(matrix, vmin=.75, vmax=1, cmap="Greens")
        for (row, column), value in np.ndenumerate(matrix):
            if np.isfinite(value):
                label = f"{100 * value:.1f}" if name == "Label agreement" else f"{value:.2f}"
                axis.text(column, row, label, va="center", ha="center", fontsize=6.3,
                          color="white" if value > .92 else INK)
        axis.set(title=name + (" (%)" if name == "Label agreement" else ""), xticks=range(4),
                 yticks=range(4), xticklabels=names, yticklabels=names)
        axis.tick_params(axis="x", rotation=45, labelsize=6, length=0)
        axis.tick_params(axis="y", labelsize=6, length=0)
    save(figure, "paired_predictions")


def profile_scores():
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    score_json = re.search(r'<script id="prediction-data" type="application/json">(.*?)</script>', html, re.S)[1]
    scores = json.loads(score_json)["graph_scores"]
    figure, axis = plt.subplots(figsize=(WIDE, 2.24), layout="constrained")
    profiles = range(1, 1 + len(scores["central-no-added-privacy"]))
    for key, label, color, line, marker in [
        ("central-no-added-privacy", "Centralized", GREEN, "-", "o"),
        ("iid-moderate", "IID, moderate", BLUE, "--", "s"),
        ("noniid-strongest", "Non-IID, strongest", COPPER, ":", "^"),
    ]:
        axis.plot(profiles, scores[key], line, marker=marker, markersize=2.6, label=label, color=color, linewidth=1.5)
    axis.set(xlabel="Held-out profiles ordered by the centralized score", ylabel="Model score",
             xticks=[1, 5, 9, 13, 17, 21, 24], xlim=(1, 24), ylim=(0, 1.04))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    grid(axis)
    legend_below(figure, axis, 3)
    save(figure, "profile_scores")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    for plot in (workflow, federated_round, client_profiles, test_metrics, discrimination_curves,
                 confusion_matrices, shap_values, shap_stability, classifier_selection, paired_predictions,
                 profile_scores):
        plot()
