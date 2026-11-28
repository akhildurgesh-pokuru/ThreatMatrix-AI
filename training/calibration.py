"""Probability calibration, fitted on the calibration partition only.

Candidates: none (probability models only), sigmoid (Platt scaling on the model's
logit or margin), temperature scaling (neural networks) and isotonic regression.
The method with the lowest Brier score on the *validation* partition is kept.
No test data is used here.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from evaluation.metrics_utils import expected_calibration_error, reliability_bins

EPS = 1e-7


def to_logit(scores: np.ndarray, score_type: str) -> np.ndarray:
    scores = np.asarray(scores, np.float64)
    if score_type == "margin":
        return scores
    p = np.clip(scores, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


class Calibrator:
    """Serialisable as plain JSON (no pickled objects)."""

    def __init__(self, method: str, score_type: str, params: dict | None = None):
        self.method, self.score_type, self.params = method, score_type, params or {}

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "Calibrator":
        logit = to_logit(scores, self.score_type)
        if self.method == "sigmoid":
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y)
            self.params = {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
        elif self.method == "temperature":
            def nll(log_t):
                p = np.clip(_expit(logit / np.exp(log_t)), EPS, 1 - EPS)
                return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            res = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
            self.params = {"temperature": float(np.exp(res.x))}
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(logit, y)
            self.params = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
        elif self.method != "none":
            raise ValueError(f"Unknown calibration method: {self.method}")
        elif self.score_type != "probability":
            raise ValueError("Margins cannot be used as probabilities.")
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if self.method == "none":
            return np.clip(np.asarray(scores, np.float64), 0.0, 1.0)
        logit = to_logit(scores, self.score_type)
        if self.method == "sigmoid":
            return _expit(self.params["a"] * logit + self.params["b"])
        if self.method == "temperature":
            return _expit(logit / self.params["temperature"])
        return np.clip(np.interp(logit, self.params["x"], self.params["y"]), 0.0, 1.0)

    def to_dict(self) -> dict:
        return {"method": self.method, "score_type": self.score_type, "params": self.params}

    @classmethod
    def from_dict(cls, data: dict) -> "Calibrator":
        return cls(data["method"], data["score_type"], data["params"])


def summarise(y: np.ndarray, prob: np.ndarray) -> dict:
    return {"brier_score": float(np.mean((prob - y) ** 2)),
            "expected_calibration_error": expected_calibration_error(y, prob),
            "reliability": reliability_bins(y, prob)}


def select_calibrator(score_type: str, neural: bool, cal_scores, cal_y, val_scores, val_y):
    methods = ["sigmoid", "isotonic"]
    if score_type == "probability":
        methods.insert(0, "none")
    if neural:
        methods.append("temperature")
    report, fitted = {}, {}
    for method in methods:
        cal = Calibrator(method, score_type).fit(cal_scores, cal_y)
        fitted[method] = cal
        report[method] = summarise(val_y, cal.transform(val_scores))
    best = min(report, key=lambda m: (round(report[m]["brier_score"], 6), methods.index(m)))
    return fitted[best], report
