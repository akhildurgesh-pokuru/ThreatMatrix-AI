"""Soft/hard voting ensembles of independently trained models.

An *ensemble* combines separate models' outputs; the *hybrid* CNN + BiLSTM is a
single network. Members and weights are chosen on validation data only.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def soft_vote(probabilities: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = sum(weights.values())
    return sum(weights[m] * probabilities[m] for m in weights) / total


def hard_vote(predictions: dict[str, np.ndarray]) -> np.ndarray:
    """Share of members voting malicious (a vote share, not a probability)."""
    return np.mean(np.stack(list(predictions.values())), axis=0)


def design_ensemble(y, val_prob: dict[str, np.ndarray], val_macro_f1: dict[str, float],
                    thresholds: dict[str, float], select_threshold, max_fpr: float) -> dict:
    """Try top-k equal and AP-weighted soft voting, plus hard voting, on validation data."""
    ranked = sorted(val_macro_f1, key=val_macro_f1.get, reverse=True)
    ap = {m: float(average_precision_score(y, val_prob[m])) for m in ranked}
    trials = []
    for k in range(2, min(5, len(ranked)) + 1):
        members = ranked[:k]
        for kind in ("soft", "weighted_soft"):
            if kind == "soft":
                weights = {m: 1.0 for m in members}
            else:
                # Weight by each member's gain over the weakest candidate's error.
                floor = min(ap.values())
                weights = {m: ap[m] - floor + 0.01 for m in members}
            prob = soft_vote(val_prob, weights)
            chosen = select_threshold(y, prob, max_fpr)
            trials.append({"type": kind, "weights": weights, "threshold": chosen["threshold"],
                           "validation_macro_f1": chosen["validation_at_threshold"]["macro_f1"],
                           "validation_recall": chosen["validation_at_threshold"]["recall"]})
        if k % 2 == 1:
            share = hard_vote({m: (val_prob[m] >= thresholds[m]) for m in members})
            pred = share > 0.5
            from evaluation.metrics_utils import confusion, metrics_from_confusion
            res = metrics_from_confusion(*confusion(y, pred))
            trials.append({"type": "hard", "weights": {m: 1.0 for m in members}, "threshold": 0.5,
                           "validation_macro_f1": res["macro_f1"], "validation_recall": res["recall"]})
    soft = [t for t in trials if t["type"] != "hard"]
    best = max(soft, key=lambda t: t["validation_macro_f1"])
    return {"selected": best, "trials": trials}
