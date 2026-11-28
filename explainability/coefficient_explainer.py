"""Exact additive explanations for the linear models (logistic regression, linear SVM)."""
from __future__ import annotations

import numpy as np


def local(backend, X: np.ndarray) -> tuple[np.ndarray, float, str]:
    scaler = backend.estimator.named_steps["scaler"]
    clf = backend.estimator.named_steps["classifier"]
    contributions = clf.coef_[0] * scaler.transform(X)[0]
    unit = "SVM margin" if backend.score_type == "margin" else "log-odds"
    return contributions, float(clf.intercept_[0]), unit


def global_coefficients(backend, names: list[str]) -> list[dict]:
    coef = backend.estimator.named_steps["classifier"].coef_[0]
    rows = [{"feature": n, "importance": float(abs(c)), "coefficient": float(c)} for n, c in zip(names, coef)]
    return sorted(rows, key=lambda r: -r["importance"])
