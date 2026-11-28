"""Basic data-drift monitoring with the Population Stability Index (PSI)."""
from __future__ import annotations

import numpy as np

PSI_MODERATE, PSI_MAJOR = 0.10, 0.25


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI = sum((a - e) * ln(a / e)) over quantile bins of the reference sample."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
    if len(edges) == 2:  # (near-)binary feature: split between the two observed values
        edges = np.array([-np.inf, edges.mean(), np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(reference_X, new_X, names, reference_y=None, new_y=None) -> dict:
    rows = []
    for i, name in enumerate(names):
        value = psi(reference_X[:, i], new_X[:, i])
        level = "major" if value >= PSI_MAJOR else "moderate" if value >= PSI_MODERATE else "stable"
        rows.append({"feature": name, "psi": value, "level": level})
    rows.sort(key=lambda r: -r["psi"])
    report = {"reference_rows": int(len(reference_X)), "new_rows": int(len(new_X)),
              "features": rows, "major": sum(r["level"] == "major" for r in rows),
              "moderate": sum(r["level"] == "moderate" for r in rows),
              "thresholds": {"moderate": PSI_MODERATE, "major": PSI_MAJOR}}
    if reference_y is not None and new_y is not None:
        report["malicious_rate"] = {"reference": float(np.mean(reference_y)), "new": float(np.mean(new_y))}
    return report
