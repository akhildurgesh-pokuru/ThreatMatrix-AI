"""Read-only access to evaluation artifacts. Missing results stay explicitly unavailable."""
from __future__ import annotations

import json

from preprocessing.data_loader import ROOT
from training.training_utils import ALL_MODELS, DISPLAY_NAMES, profile_paths

REPORTS = ROOT / "evaluation" / "reports"


def _read(path):
    return json.loads(path.read_text()) if path.exists() else None


class MetricsService:
    def __init__(self, profile: str):
        self.profile = profile
        self.paths = profile_paths(profile)

    def model_report(self, model_id: str, detail: bool = True) -> dict:
        if model_id not in (*ALL_MODELS, "ensemble"):
            raise KeyError(model_id)
        report = _read(self.paths.evaluation / "metrics" / f"{model_id}.json")
        out = {"model_id": model_id, "display_name": DISPLAY_NAMES.get(model_id, "Soft-voting ensemble"),
               "profile": self.profile, "status": "evaluated" if report else "pending", "test": None}
        meta = _read(self.paths.metadata(model_id)) if model_id in ALL_MODELS else None
        calib = _read(self.paths.models / f"{model_id}.calibration.json") if model_id in ALL_MODELS else None
        if report:
            skip = () if detail else ("curves", "reliability", "by_source")
            out["test"] = {k: v for k, v in report.items() if k not in skip}
        if calib:
            out["validation"] = calib["validation_metrics"]
            out["train"] = calib["train_metrics"]
        if detail and meta:
            out["training"] = {k: meta.get(k) for k in (
                "history", "boosting_history", "best_epoch", "best_iteration", "hyperparameters", "search",
                "experiments", "sample_counts", "training_seconds", "artifact_bytes", "layers", "parameters",
                "model_summary", "convergence", "truncation_rate_train", "implementation")}
        if detail and calib:
            out["calibration"] = {"method": calib["calibrator"]["method"],
                                  "comparison": calib["calibration_comparison"],
                                  "threshold": calib["threshold"], "risk_bands": calib["risk_bands"],
                                  "validation_curves": calib["validation_curves"]}
        if detail and model_id == "ensemble":
            out["ensemble"] = _read(self.paths.models / "ensemble.json")
        return out

    def all_reports(self) -> dict:
        return {"profile": self.profile,
                "models": [self.model_report(m, detail=False) for m in (*ALL_MODELS, "ensemble")]}

    def curves(self) -> dict:
        out = []
        for model_id in (*ALL_MODELS, "ensemble"):
            report = _read(self.paths.evaluation / "metrics" / f"{model_id}.json")
            if report:
                out.append({"model_id": model_id, "display_name": report["display_name"], **report["curves"],
                            "reliability": report["reliability"]})
        return {"profile": self.profile, "models": out}

    def comparison(self) -> dict | None:
        return _read(self.paths.evaluation / "metrics" / "model_comparison.json")

    def global_explanation(self, model_id: str) -> dict | None:
        if model_id not in ALL_MODELS:
            raise KeyError(model_id)
        return _read(self.paths.evaluation / "reports" / "explanations" / f"{model_id}.json")

    def dataset(self) -> dict:
        return {"audit": _read(REPORTS / "dataset_audit.json"),
                "preparation": _read(REPORTS / "preparation_summary.json"),
                "split": _read(ROOT / "data" / "splits" / self.profile / "manifest.json")
                or _read(self.paths.evaluation / "reports" / "split_manifest.json")}
