"""Calibration, threshold selection, ensemble design and production-model choice.

Everything here uses the calibration and validation partitions only; run it
before any test evaluation. The results are frozen next to the model artifacts.

Usage: python -m training.finalize --profile development
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from evaluation.metrics_utils import binary_metrics, curves
from inference.ensemble import design_ensemble
from inference.model_loader import load_backend, score_partition
from inference.model_registry import build_registry, calibration_path
from preprocessing.data_loader import load_config
from training.calibration import select_calibrator, summarise
from training.experiment_tracker import log_event, now
from training.runner import file_sha256
from training.threshold_selection import risk_bands, select_threshold
from training.training_utils import ALL_MODELS, input_kind, prepare_data, profile_paths

ENSEMBLE_MIN_GAIN = 0.001


def finalize(profile: str, models: list[str] | None = None) -> dict:
    cfg = load_config("training")
    data, paths = prepare_data(profile), profile_paths(profile)
    y_val, y_cal = data.y["validation"], data.y["calibration"]
    val_prob: dict[str, np.ndarray] = {}
    val_f1, thresholds = {}, {}
    for model_id in models or ALL_MODELS:
        artifact, meta_path = paths.model_artifact(model_id), paths.metadata(model_id)
        if not (artifact.exists() and meta_path.exists()):
            print(f"[{model_id}] not trained; skipped")
            continue
        meta = json.loads(meta_path.read_text())
        if file_sha256(artifact) != meta["artifact_sha256"] or meta["split_id"] != data.manifest["split_id"]:
            print(f"[{model_id}] artifact is stale or modified; retrain it. Skipped.")
            continue
        backend = load_backend(model_id, artifact, data.preprocessor, data.tokenizer)
        cal_scores = score_partition(backend, data, "calibration")
        val_scores = score_partition(backend, data, "validation")
        train_scores = score_partition(backend, data, "train")
        calibrator, report = select_calibrator(backend.score_type, input_kind(model_id) != "numeric",
                                               cal_scores, y_cal, val_scores, y_val)
        prob = calibrator.transform(val_scores)
        chosen = select_threshold(y_val, prob, cfg["threshold"]["max_false_positive_rate"])
        t = chosen["threshold"]
        bands = risk_bands(y_val, prob, t, cfg["risk_bands"]["suspicious_from"], cfg["risk_bands"]["malicious_from"])
        record = {
            "model_id": model_id, "artifact_sha256": meta["artifact_sha256"], "frozen_at": now(),
            "calibrator": calibrator.to_dict(), "selected_by": "lowest validation Brier score",
            "calibration_comparison": report, "threshold": chosen, "risk_bands": bands,
            "train_metrics": binary_metrics(data.y["train"], calibrator.transform(train_scores), t),
            "validation_metrics": binary_metrics(y_val, prob, t),
            "validation_curves": curves(y_val, prob),
            "validation_reliability": summarise(y_val, prob)["reliability"],
        }
        calibration_path(paths, model_id).write_text(json.dumps(record, indent=1))
        val_prob[model_id], thresholds[model_id] = prob, t
        val_f1[model_id] = record["validation_metrics"]["macro_f1"]
        print(f"[{model_id}] calibration={calibrator.method} threshold={t:.3f} "
              f"validation macro F1={val_f1[model_id]:.4f}", flush=True)
    if models:  # partial run: keep the existing ensemble and production choice
        return build_registry(profile)
    if not val_f1:
        raise RuntimeError("No trained model is available to finalise.")

    best = max(val_f1, key=val_f1.get)
    production = {"model_id": best, "validation_macro_f1": val_f1[best],
                  "reason": f"highest validation macro F1 ({val_f1[best]:.4f}) among single models"}
    ensemble_path = paths.models / "ensemble.json"
    ensemble_path.unlink(missing_ok=True)
    if len(val_f1) >= 2:
        design = design_ensemble(y_val, val_prob, val_f1, thresholds, select_threshold,
                                 cfg["threshold"]["max_false_positive_rate"])
        chosen = design["selected"]
        weights = chosen["weights"]
        total = sum(weights.values())
        prob = sum(weights[m] * val_prob[m] for m in weights) / total
        gain = chosen["validation_macro_f1"] - val_f1[best]
        ensemble = {
            **chosen, "trials": design["trials"], "gain_over_best_single": gain,
            "used_in_production": gain >= ENSEMBLE_MIN_GAIN,
            "artifact_sha256": {m: json.loads(paths.metadata(m).read_text())["artifact_sha256"] for m in weights},
            "risk_bands": {k: v for k, v in risk_bands(
                y_val, prob, chosen["threshold"], cfg["risk_bands"]["suspicious_from"],
                cfg["risk_bands"]["malicious_from"]).items()},
            "validation_metrics": binary_metrics(y_val, prob, chosen["threshold"]),
            "selection_data": "validation partition only",
        }
        ensemble_path.write_text(json.dumps(ensemble, indent=1))
        if ensemble["used_in_production"]:
            production = {"model_id": "ensemble", "validation_macro_f1": chosen["validation_macro_f1"],
                          "reason": f"soft-voting ensemble improved validation macro F1 by {gain:.4f} over {best}"}
        else:
            production["reason"] += f"; the best ensemble changed it by only {gain:+.4f}"
    (paths.models / "production.json").write_text(json.dumps(production, indent=2))
    # A copy of the split description travels with the results (deployments do not ship data/).
    report = paths.evaluation / "reports" / "split_manifest.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(data.manifest, indent=2))
    log_event("finalized", profile=profile, production=production)
    print("default model:", production["model_id"], "-", production["reason"])
    return build_registry(profile)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS)
    args = ap.parse_args()
    finalize(args.profile, args.models)
