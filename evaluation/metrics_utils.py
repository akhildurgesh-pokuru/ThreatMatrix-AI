"""Metric definitions. The positive class is always *malicious* (label 1)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score, roc_curve)


def _div(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def _mean(*values):
    present = [v for v in values if v is not None]
    return float(np.mean(present)) if present else None


def confusion(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp = int(np.sum(y & pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    tn = int(np.sum(~y & ~pred))
    return tn, fp, fn, tp


def metrics_from_confusion(tn: int, fp: int, fn: int, tp: int) -> dict:
    precision = _div(tp, tp + fp) or 0.0
    recall = _div(tp, tp + fn)
    f1 = _div(2 * tp, 2 * tp + fp + fn) or 0.0
    benign_precision = _div(tn, tn + fn) or 0.0
    specificity = _div(tn, tn + fp)
    benign_f1 = _div(2 * tn, 2 * tn + fp + fn) or 0.0
    n = tn + fp + fn + tp
    support_mal, support_ben = tp + fn, tn + fp
    return {
        "samples": n, "malicious_samples": support_mal, "benign_samples": support_ben,
        "accuracy": _div(tp + tn, n),
        "precision": precision, "recall": recall, "f1": f1,
        "benign_precision": benign_precision, "benign_recall": specificity, "benign_f1": benign_f1,
        "macro_precision": (precision + benign_precision) / 2,
        "macro_recall": _mean(recall, specificity),
        "macro_f1": (f1 + benign_f1) / 2,
        "weighted_f1": _div(f1 * support_mal + benign_f1 * support_ben, n),
        "balanced_accuracy": _mean(recall, specificity),
        "true_positives": tp, "true_negatives": tn, "false_positives": fp, "false_negatives": fn,
        "false_positive_rate": _div(fp, fp + tn), "false_negative_rate": _div(fn, fn + tp),
        "specificity": specificity,
    }


def binary_metrics(y: np.ndarray, scores: np.ndarray, threshold: float, probabilities: bool = True) -> dict:
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    result = metrics_from_confusion(*confusion(y, scores >= threshold))
    result["threshold"] = float(threshold)
    both = len(np.unique(y)) == 2
    result["roc_auc"] = float(roc_auc_score(y, scores)) if both else None
    result["average_precision"] = float(average_precision_score(y, scores)) if both else None
    if both:
        p, r, _ = precision_recall_curve(y, scores)
        # Trapezoidal area under the PR curve, reported next to average precision.
        result["pr_auc"] = float(-np.sum(np.diff(r) * (p[1:] + p[:-1]) / 2))
    else:
        result["pr_auc"] = None
    if probabilities:
        result["brier_score"] = float(np.mean((scores - y) ** 2))
        result["expected_calibration_error"] = expected_calibration_error(y, scores)
    return result


def reliability_bins(y: np.ndarray, prob: np.ndarray, bins: int = 15) -> list[dict]:
    prob = np.asarray(prob, np.float64)
    index = np.minimum((prob * bins).astype(int), bins - 1)
    out = []
    for b in range(bins):
        mask = index == b
        if mask.any():
            out.append({"lower": b / bins, "upper": (b + 1) / bins, "count": int(mask.sum()),
                        "mean_predicted": float(prob[mask].mean()), "observed_rate": float(np.mean(y[mask]))})
    return out


def expected_calibration_error(y: np.ndarray, prob: np.ndarray, bins: int = 15) -> float:
    total = len(y)
    return float(sum(b["count"] / total * abs(b["mean_predicted"] - b["observed_rate"])
                     for b in reliability_bins(np.asarray(y), prob, bins)))


def _downsample(x: np.ndarray, y: np.ndarray, points: int) -> list[list[float]]:
    if len(x) > points:
        # Space the kept points evenly along the curve length so that bends are preserved.
        length = np.concatenate([[0], np.cumsum(np.abs(np.diff(x)) + np.abs(np.diff(y)))])
        keep = np.unique(np.concatenate([
            np.searchsorted(length, np.linspace(0, length[-1], points)).clip(0, len(x) - 1), [0, len(x) - 1]]))
        x, y = x[keep], y[keep]
    return [[round(float(a), 6), round(float(b), 6)] for a, b in zip(x, y)]


def curves(y: np.ndarray, scores: np.ndarray, points: int = 200) -> dict:
    if len(np.unique(y)) < 2:
        return {"roc": [], "pr": []}
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    return {"roc": _downsample(fpr, tpr, points), "pr": _downsample(recall[::-1], precision[::-1], points)}
