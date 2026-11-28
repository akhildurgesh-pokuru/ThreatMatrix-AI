"""The central registry: what is available, how to load it and how it performed."""
from __future__ import annotations

import json
from pathlib import Path

from preprocessing.data_loader import file_fingerprint, resolve_paths
from preprocessing.feature_schema import schema_version
from training.experiment_tracker import now, read_status
from training.training_utils import (ALL_MODELS, ARTIFACT_NAMES, DISPLAY_NAMES, ProfilePaths, input_kind,
                                     profile_paths)

TYPES = {"numeric": "numerical-feature model", "char": "character-level deep model", "dual": "dual-input deep model"}


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def calibration_path(paths: ProfilePaths, model_id: str) -> Path:
    return paths.models / f"{model_id}.calibration.json"


def _dataset_fingerprint() -> str | None:
    path = resolve_paths()["train_csv"]
    return file_fingerprint(path) if path.exists() else None  # inference-only installs have no dataset


def build_registry(profile: str) -> dict:
    paths = profile_paths(profile)
    previous = _read(paths.registry) or {}
    status = read_status().get("runs", {})
    entries = {}
    for model_id in ALL_MODELS:
        meta = _read(paths.metadata(model_id))
        calib = _read(calibration_path(paths, model_id))
        test = _read(paths.evaluation / "metrics" / f"{model_id}.json")
        artifact = paths.model_artifact(model_id)
        entry = {"model_id": model_id, "display_name": DISPLAY_NAMES[model_id],
                 "model_type": TYPES[input_kind(model_id)], "input_kind": input_kind(model_id),
                 "artifact": str(artifact.relative_to(paths.artifacts)),
                 "primary_research_model": model_id == "cnn_bilstm"}
        if meta is None or not artifact.exists():
            run = status.get(f"{profile}:{model_id}", {})
            entry.update(available=False, training_status=run.get("status", "Pending"), error=run.get("error"))
            entries[model_id] = entry
            continue
        ready = bool(calib and calib.get("artifact_sha256") == meta["artifact_sha256"])
        current_test = test if test and test.get("artifact_sha256") == meta["artifact_sha256"] else None
        entry.update(
            available=ready,
            training_status="Completed" if ready else "Partially completed",
            version=meta["version"], architecture=meta.get("implementation"),
            layers=meta.get("layers"), parameters=meta.get("parameters"),
            preprocessor=str(paths.preprocessor.relative_to(paths.artifacts))
            if input_kind(model_id) != "char" else None,
            tokenizer=str(paths.tokenizer.relative_to(paths.artifacts))
            if input_kind(model_id) != "numeric" else None,
            feature_schema_version=meta["feature_schema"], dataset_fingerprint=meta["dataset_fingerprint"],
            split_id=meta["split_id"], training_date=meta["trained_at"], training_profile=meta["profile"],
            training_samples=meta["sample_counts"]["train"],
            validation_samples=meta["sample_counts"]["validation"],
            calibration_samples=meta["sample_counts"]["calibration"],
            test_samples=current_test["subsets"]["official"]["samples"] if current_test else None,
            hyperparameters=meta.get("hyperparameters"), training_seconds=meta["training_seconds"],
            artifact_sha256=meta["artifact_sha256"], artifact_bytes=meta["artifact_bytes"],
            calibration_method=calib["calibrator"]["method"] if ready else None,
            decision_threshold=calib["threshold"]["threshold"] if ready else None,
            risk_bands={k: calib["risk_bands"][k] for k in ("suspicious_from", "malicious_from")} if ready else None,
            validation_metrics=calib["validation_metrics"] if ready else None,
            test_metrics=current_test["subsets"]["official"] if current_test else None,
        )
        entries[model_id] = entry
    ensemble = _read(paths.models / "ensemble.json")
    production = _read(paths.models / "production.json")
    registry = {"project": "SafeURL-AI", "profile": profile, "generated_at": now(),
                "feature_schema_version": schema_version(),
                "dataset_fingerprint_train": previous.get("dataset_fingerprint_train") or _dataset_fingerprint(),
                "default_model": (production or {}).get("model_id"),
                "default_model_reason": (production or {}).get("reason"),
                "ensemble": ensemble, "models": entries}
    paths.registry.parent.mkdir(parents=True, exist_ok=True)
    tmp = paths.registry.with_suffix(".tmp")
    tmp.write_text(json.dumps(registry, indent=2))
    tmp.replace(paths.registry)
    return registry


__all__ = ["build_registry", "calibration_path", "ARTIFACT_NAMES"]
