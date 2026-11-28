"""The unified service used by the API: one model, all models, ensemble and explanations."""
from __future__ import annotations

import hashlib

from explainability.explanation_service import ExplanationService
from explainability.url_indicators import indicators
from inference.predictor import ModelError, Predictor
from inference.risk_classifier import predict_class, risk_level
from preprocessing.feature_extractor import extract_features
from preprocessing.url_parser import CANONICALIZATION_VERSION, validate_user_url
from training.training_utils import ALL_MODELS, DISPLAY_NAMES


class InferenceService:
    def __init__(self, profile: str = "development"):
        self.predictor = Predictor(profile)
        self.explainer = ExplanationService()

    def default_model(self) -> str:
        registry = self.predictor.registry()
        model = registry.get("default_model")
        if not model:
            raise ModelError("model_unavailable", "No default model has been selected. Run training.finalize.")
        return model

    def warm_up(self) -> None:
        """Load the default model (or every ensemble member) so the first request is not slow."""
        default = self.default_model()
        members = self.predictor.registry()["ensemble"]["weights"] if default == "ensemble" else [default]
        for model_id in members:
            self.predictor.predict_canonical("example.com", model_id)

    def predict(self, url: str, model_id: str | None = None) -> dict:
        parsed = validate_user_url(url)
        model_id = model_id or self.default_model()
        if model_id == "ensemble":
            return {**self._ensemble(parsed.canonical), "analysed_form": parsed.canonical}
        return {**self.predictor.predict_canonical(parsed.canonical, model_id), "analysed_form": parsed.canonical}

    def _ensemble(self, canonical: str, cache: dict | None = None) -> dict:
        registry = self.predictor.registry()
        spec = registry.get("ensemble")
        if not spec:
            raise ModelError("model_unavailable", "No validated ensemble is available.")
        weights, total = spec["weights"], 0.0
        probability, elapsed = 0.0, 0.0
        for member, weight in weights.items():
            if self.predictor.entry(member)["artifact_sha256"] != spec["artifact_sha256"][member]:
                raise ModelError("model_unavailable", "The ensemble is out of date. Run training.finalize.")
            result = (cache or {}).get(member) or self.predictor.predict_canonical(canonical, member)
            probability += weight * result["malicious_probability"]
            elapsed += result["inference_time_ms"]  # model loading time is not part of prediction latency
            total += weight
        probability /= total
        return {"model_id": "ensemble", "model_name": "Soft-voting ensemble",
                "model_version": "ensemble-" + hashlib.sha256(
                    "".join(spec["artifact_sha256"][m] for m in sorted(weights)).encode()).hexdigest()[:8],
                "members": weights,
                "prediction": predict_class(probability, spec["threshold"]), "malicious_probability": probability,
                "risk_level": risk_level(probability, spec["risk_bands"]), "decision_threshold": spec["threshold"],
                "risk_bands": {k: spec["risk_bands"][k] for k in ("suspicious_from", "malicious_from")},
                "inference_time_ms": round(elapsed, 3), "calibration_method": "mean of calibrated members",
                "explanation_available": False, "available": True}

    def predict_all(self, url: str) -> dict:
        parsed = validate_user_url(url)
        registry = self.predictor.registry()
        results, by_id = [], {}
        for model_id in ALL_MODELS:
            try:
                result = self.predictor.predict_canonical(parsed.canonical, model_id)
                by_id[model_id] = result
            except ModelError as exc:
                result = {"model_id": model_id, "model_name": DISPLAY_NAMES[model_id], "available": False,
                          "error": exc.message, "error_code": exc.code}
            results.append(result)
        if not by_id:
            raise ModelError("model_unavailable", "No trained model is available.")
        ensemble = None
        spec = registry.get("ensemble")
        if spec and all(m in by_id for m in spec["weights"]):
            ensemble = self._ensemble(parsed.canonical, cache=by_id)
        default_id = registry.get("default_model")
        default = ensemble if default_id == "ensemble" else by_id.get(default_id)
        malicious = sum(r["prediction"] == "malicious" for r in by_id.values())
        return {
            "analysed_form": parsed.canonical, "default_model": default_id, "default_result": default,
            "results": results, "ensemble": ensemble,
            "agreement": {"models_run": len(by_id), "malicious_votes": malicious,
                          "benign_votes": len(by_id) - malicious,
                          "unanimous": malicious in (0, len(by_id)),
                          "note": "Vote counts show agreement only; they are not a probability."},
        }

    def explain(self, url: str, model_id: str | None = None) -> dict:
        parsed = validate_user_url(url)
        model_id = model_id or self.default_model()
        if model_id == "ensemble":
            model_id = max(self.predictor.registry()["ensemble"]["weights"],
                           key=self.predictor.registry()["ensemble"]["weights"].get)
        model = self.predictor.load(model_id)
        prediction = self.predictor.predict_canonical(parsed.canonical, model_id)
        with self.predictor._locks[model_id]:
            explanation = self.explainer.explain(model["backend"], parsed.canonical)
        explanation.update(model_name=prediction["model_name"], analysed_form=parsed.canonical,
                           prediction=prediction,
                           indicators=indicators(extract_features(parsed.canonical, already_canonical=True)))
        return explanation

    def features(self, url: str) -> dict:
        parsed = validate_user_url(url)
        values = extract_features(parsed.canonical, already_canonical=True)
        return {"analysed_form": parsed.canonical, "canonicalization": CANONICALIZATION_VERSION,
                "parts": {"hostname": parsed.host, "subdomain": parsed.subdomain, "domain": parsed.domain,
                          "suffix": parsed.suffix, "port": parsed.port, "path": parsed.path,
                          "query": parsed.query, "fragment": parsed.fragment,
                          "has_userinfo": bool(parsed.userinfo)},
                "https": url.strip().lower().startswith("https://"),
                "https_note": "Shown for information only. The training data has no scheme, so HTTPS is not a model input.",
                "features": values, "indicators": indicators(values)}
