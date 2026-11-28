"""TreeSHAP for the tree ensembles. XGBoost uses its built-in exact TreeSHAP."""
from __future__ import annotations

import numpy as np


class TreeShap:
    def __init__(self, backend):
        self.backend = backend
        self.explainer = None
        if backend.model_id != "xgboost":
            import shap
            self.explainer = shap.TreeExplainer(backend.estimator)

    @property
    def unit(self) -> str:
        return "uncalibrated model probability" if self.backend.model_id == "random_forest" else "log-odds"

    def values(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        """(n_samples, n_features) SHAP values towards the malicious class, and the base value."""
        if self.explainer is None:
            out = self.backend.contributions(X)
            return out[:, :-1], float(out[0, -1])
        values = self.explainer.shap_values(X, check_additivity=False)
        base = np.ravel(self.explainer.expected_value)
        if isinstance(values, list):
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, -1]
        return values, float(base[-1])
