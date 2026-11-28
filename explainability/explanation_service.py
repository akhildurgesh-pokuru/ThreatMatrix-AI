"""One entry point that picks the appropriate explanation method for each model."""
from __future__ import annotations

import numpy as np

from explainability import coefficient_explainer
from explainability.character_explainer import LogitModel, integrated_gradients, occlusion
from explainability.common import attribution_items
from explainability.shap_explainer import TreeShap

TREE_MODELS = ("random_forest", "xgboost", "gradient_boosting")
LINEAR_MODELS = ("logistic_regression", "svm")


class ExplanationService:
    def __init__(self):
        self._cache: dict = {}

    def _cached(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def explain(self, backend, url: str, top_k: int = 15) -> dict:
        """Local explanation of one canonical URL for one loaded backend."""
        model_id = backend.model_id
        inputs = backend.inputs_from_urls([url])
        names = backend.preprocessor.feature_names_
        result = {"model_id": model_id, "source": "model-derived", "features": [], "characters": [], "segments": []}

        if model_id in LINEAR_MODELS or model_id in TREE_MODELS:
            if model_id in LINEAR_MODELS:
                values, base, unit = coefficient_explainer.local(backend, inputs["X"])
                method = "Linear coefficient x standardised feature value"
            else:
                explainer = self._cached(("shap", id(backend)), lambda: TreeShap(backend))
                matrix, base = explainer.values(inputs["X"])
                values, unit, method = matrix[0], explainer.unit, "TreeSHAP"
            shown = self._visible(names, inputs["X"][0], values)
            result.update(method=method, unit=unit, base_value=base,
                          features=attribution_items(*shown, top_k=top_k))
            return result

        logit_model = self._cached(("logit", id(backend)), lambda: LogitModel(backend))
        if model_id == "mlp":
            scaled = backend.scaler.transform(inputs["X"]).astype(np.float32)
            values, base = integrated_gradients(backend, scaled)
            result.update(method="Integrated gradients (baseline: training mean)", unit="log-odds",
                          base_value=base,
                          features=attribution_items(*self._visible(names, inputs["X"][0], values), top_k=top_k))
            return result

        scaled = None
        if backend.kind == "dual":
            scaled = backend.scaler.transform(inputs["X"]).astype(np.float32)
        occ = occlusion(logit_model, url, inputs["seq"], scaled)
        result.update(method="Character and segment occlusion", unit="change in log-odds",
                      characters=occ["characters"], segments=occ["segments"][:top_k],
                      truncated=occ["truncated"], analysed_characters=occ["analysed_characters"])
        if scaled is not None:
            seq = inputs["seq"].astype(np.int32)
            values, _ = integrated_gradients(backend, scaled, seq=seq)
            blank = np.where(seq > 0, 1, 0).astype(np.int32)
            full = logit_model([seq, scaled])[0]
            result["features"] = attribution_items(*self._visible(names, inputs["X"][0], values), top_k=top_k)
            result["branches"] = {
                "numeric_features": float(full - logit_model([seq, np.zeros_like(scaled)])[0]),
                "characters": float(full - logit_model([blank, scaled])[0]),
                "meaning": "change in log-odds when that branch's input is replaced by a neutral baseline",
            }
            result["method"] += " + integrated gradients on numerical features"
        return result

    @staticmethod
    def _visible(names, raw, attributions):
        """Merge the one-hot TLD columns into one row so the explanation stays readable."""
        keep = [i for i, n in enumerate(names) if not n.startswith("tld=")]
        tld = [i for i, n in enumerate(names) if n.startswith("tld=")]
        active = next((names[i] for i in tld if raw[i] == 1), "tld=other")
        out_names = [names[i] for i in keep] + [active]
        out_values = [raw[i] for i in keep] + [1.0]
        out_attr = [attributions[i] for i in keep] + [float(np.sum(attributions[tld]))]
        return out_names, out_values, out_attr
