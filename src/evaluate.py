"""Held-out classification metrics and SHAP agreement."""
import numpy as np

from model import THRESHOLD


METRICS = ("auc", "accuracy", "precision", "recall", "f1", "brier")
TOP_K = 3


def ranks(values):
    """One-based average ranks for tied values."""
    order = np.argsort(values, kind="stable")
    ordered = np.asarray(values)[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], len(values)]
    average_ranks = np.empty(len(values))
    average_ranks[order] = np.repeat((starts + 1 + ends) / 2, ends - starts)
    return average_ranks


def auc(labels, scores):
    """Compute ROC-AUC from score ranks, giving tied pairs half credit."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    positive_rank_sum = ranks(scores)[labels == 1].sum()
    minimum_rank_sum = positives * (positives + 1) / 2
    return float((positive_rank_sum - minimum_rank_sum) / (positives * negatives))


def roc_points(labels, scores):
    """Return a bounded number of empirical threshold points for the saved ROC."""
    order = np.argsort(-scores, kind="stable")
    decreasing = scores[order]
    ordered_labels = labels[order]
    positives = np.cumsum(ordered_labels)
    negatives = np.cumsum(1 - ordered_labels)
    distinct = np.flatnonzero(np.r_[decreasing[:-1] != decreasing[1:], True])
    false_positive_rate = np.r_[0, negatives[distinct] / negatives[-1]]
    true_positive_rate = np.r_[0, positives[distinct] / positives[-1]]
    point_count = len(false_positive_rate)
    selected = np.unique(np.linspace(0, point_count - 1, min(150, point_count), dtype=int))
    return np.column_stack((false_positive_rate[selected], true_positive_rate[selected])).tolist()


def classify(labels, scores):
    """Summarize held-out scores and confusion counts at the study threshold."""
    predicted = scores >= THRESHOLD
    tp = int((predicted & (labels == 1)).sum())
    tn = int((~predicted & (labels == 0)).sum())
    fp, fn = int(predicted.sum()) - tp, int(labels.sum()) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    return {
        "auc": auc(labels, scores),
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "brier": float(np.mean((scores - labels) ** 2)),
        "confusion": dict(tn=tn, fp=fp, fn=fn, tp=tp),
    }


def compare(left, right):
    """Compare two dataset-wide SHAP rankings by top-K overlap and Spearman."""
    top_left = np.argsort(-left, kind="stable")[:TOP_K]
    top_right = np.argsort(-right, kind="stable")[:TOP_K]
    left_ranks, right_ranks = ranks(left), ranks(right)
    left_ranks -= left_ranks.mean()
    right_ranks -= right_ranks.mean()
    rank_norm = np.linalg.norm(left_ranks) * np.linalg.norm(right_ranks)
    spearman = float(np.clip((left_ranks @ right_ranks) / rank_norm, -1, 1)) if rank_norm else None
    return dict(top3=len(set(top_left) & set(top_right)) / TOP_K, spearman=spearman)


def local_overlap(left, right):
    """Average top-3 agreement for the same held-out records across two fits."""
    top_left = np.argsort(-np.abs(left), axis=1, kind="stable")[:, :TOP_K]
    top_right = np.argsort(-np.abs(right), axis=1, kind="stable")[:, :TOP_K]
    matches = (top_left[:, :, None] == top_right[:, None, :]).any(axis=2)
    return float(matches.mean())


def summary(values):
    """Report available observations, their mean, and sample standard deviation."""
    values = [value for value in values if value is not None]
    return dict(mean=float(np.mean(values)) if values else None,
                sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                n=len(values))
