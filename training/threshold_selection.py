"""Decision threshold and risk bands, chosen on the validation partition only.

Rule: among thresholds whose false-positive rate does not exceed the configured
cap, find the best macro F1; of all thresholds within ``tolerance`` of that best,
take the one with the highest malicious recall.
"""
from __future__ import annotations

import numpy as np

from evaluation.metrics_utils import metrics_from_confusion


def threshold_table(y: np.ndarray, prob: np.ndarray, grid: np.ndarray | None = None) -> list[dict]:
    grid = np.round(np.arange(0.02, 0.981, 0.005), 3) if grid is None else grid
    y = np.asarray(y).astype(bool)
    pos = np.sort(prob[y])
    neg = np.sort(prob[~y])
    rows = []
    for t in grid:
        fn = int(np.searchsorted(pos, t, side="left"))
        tn = int(np.searchsorted(neg, t, side="left"))
        rows.append({"threshold": float(t), **metrics_from_confusion(tn, len(neg) - tn, fn, len(pos) - fn)})
    return rows


def select_threshold(y, prob, max_fpr: float = 0.02, tolerance: float = 0.002) -> dict:
    rows = threshold_table(y, prob)
    allowed = [r for r in rows if r["false_positive_rate"] <= max_fpr]
    constrained = bool(allowed)
    pool = allowed or rows
    best_f1 = max(r["macro_f1"] for r in pool)
    near = [r for r in pool if r["macro_f1"] >= best_f1 - tolerance]
    chosen = max(near, key=lambda r: (r["recall"], r["macro_f1"]))
    keys = ("threshold", "macro_f1", "recall", "precision", "false_positive_rate", "false_negative_rate")
    return {
        "threshold": chosen["threshold"],
        "rule": (f"highest recall within {tolerance} of the best macro F1, "
                 + (f"subject to validation FPR <= {max_fpr}" if constrained
                    else f"no threshold met FPR <= {max_fpr}, so the cap was not applied")),
        "fpr_cap_satisfied": constrained,
        "validation_at_threshold": {k: chosen[k] for k in keys},
        "curve": [{k: r[k] for k in keys} for r in rows[::6]],
    }


def risk_bands(y, prob, threshold: float, suspicious_from: float, malicious_from: float) -> dict:
    """Display bands that never contradict the binary decision, with validation evidence."""
    low = float(min(suspicious_from, threshold))
    high = float(max(malicious_from, threshold))
    y = np.asarray(y)
    evidence = {}
    for name, mask in (("likely_safe", prob < low), ("suspicious", (prob >= low) & (prob < high)),
                       ("likely_malicious", prob >= high)):
        evidence[name] = {"samples": int(mask.sum()),
                          "share": float(mask.mean()),
                          "observed_malicious_rate": float(y[mask].mean()) if mask.any() else None}
    return {"suspicious_from": low, "malicious_from": high, "validation_evidence": evidence}
