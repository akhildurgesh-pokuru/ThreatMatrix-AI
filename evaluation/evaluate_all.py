"""Held-out evaluation of saved, frozen models on the official test file.

Nothing is fitted or tuned here. Thresholds and calibrators come from
``training.finalize``. Results are reported for three subsets:

* official                  - every test row
* url_overlap_controlled    - rows whose canonical URL is absent from the training file
* domain_overlap_controlled - rows whose registrable domain is absent from the training file

Usage: python -m evaluation.evaluate_all --profile development
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.metrics_utils import (binary_metrics, confusion, curves, metrics_from_confusion,
                                      reliability_bins)
from inference.ensemble import soft_vote
from inference.model_loader import load_backend
from inference.model_registry import build_registry, calibration_path
from preprocessing import prepare
from preprocessing.data_loader import ROOT, file_fingerprint, load_config, resolve_paths
from preprocessing.feature_extractor import extract_matrix
from training.calibration import Calibrator
from training.experiment_tracker import log_event, now, set_run
from training.runner import file_sha256
from training.training_utils import ALL_MODELS, DISPLAY_NAMES, prepare_data, profile_paths

CHUNK = 200_000
LATENCY_SAMPLES = 200


def hardware() -> dict:
    info = {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version()}
    try:
        info["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        info["memory_gb"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30
        batt = subprocess.check_output(["pmset", "-g", "batt"], text=True)
        info["power_source"] = "battery" if "Battery Power" in batt else "mains"
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def load_frozen(paths, data, model_id):
    artifact, meta_path, calib_path = (paths.model_artifact(model_id), paths.metadata(model_id),
                                       calibration_path(paths, model_id))
    if not (artifact.exists() and meta_path.exists() and calib_path.exists()):
        return None
    meta, calib = json.loads(meta_path.read_text()), json.loads(calib_path.read_text())
    digest = file_sha256(artifact)
    if digest != meta["artifact_sha256"] or digest != calib["artifact_sha256"]:
        raise RuntimeError(f"{model_id}: artifact, metadata and calibration do not match. Re-run finalize.")
    start = time.perf_counter()
    backend = load_backend(model_id, artifact, data.preprocessor, data.tokenizer)
    load_seconds = time.perf_counter() - start
    return {"meta": meta, "calib": calib, "backend": backend, "load_seconds": load_seconds,
            "calibrator": Calibrator.from_dict(calib["calibrator"])}


def latency(model, urls: list[str]) -> dict:
    """Single-URL latency: preprocessing + inference + calibration, after a warm-up call."""
    backend, calibrator = model["backend"], model["calibrator"]
    calibrator.transform(backend.score_urls(urls[:1]))
    times = []
    for url in urls:
        start = time.perf_counter()
        calibrator.transform(backend.score_urls([url]))
        times.append((time.perf_counter() - start) * 1000)
    return {"mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)), "samples": len(times)}


def subset_report(y, prob, threshold, table) -> dict:
    subsets = {
        "official": np.ones(len(y), bool),
        "url_overlap_controlled": ~table["url_in_train"],
        "domain_overlap_controlled": ~table["domain_in_train"],
    }
    return {name: binary_metrics(y[mask], prob[mask], threshold) for name, mask in subsets.items()}


def breakdowns(y, prob, threshold, table) -> dict:
    pred = prob >= threshold
    by_source = []
    for source in np.unique(table["source"]):
        mask = table["source"] == source
        res = metrics_from_confusion(*confusion(y[mask], pred[mask]))
        by_source.append({"source": str(source), "samples": res["samples"],
                          "malicious_samples": res["malicious_samples"], "accuracy": res["accuracy"],
                          "false_positive_rate": res["false_positive_rate"],
                          "false_negative_rate": res["false_negative_rate"]})
    by_shape = {}
    for name, mask in (("bare_domain", ~table["has_path"]), ("with_path_or_query", table["has_path"])):
        by_shape[name] = binary_metrics(y[mask], prob[mask], threshold)
    return {"by_source": sorted(by_source, key=lambda r: -r["samples"]), "by_url_shape": by_shape}


def evaluate(profile: str, models: list[str] | None = None, limit: int | None = None) -> dict:
    prepare.run()
    data, paths = prepare_data(profile), profile_paths(profile)
    wanted = models or list(ALL_MODELS)
    frozen = {}
    for model_id in wanted:
        model = load_frozen(paths, data, model_id)
        if model is None:
            print(f"[{model_id}] no finalised artifact; reported as unavailable", flush=True)
        else:
            frozen[model_id] = model
    if not frozen:
        raise RuntimeError("No finalised model to evaluate. Train, then run training.finalize.")

    # SAFEURL_EVAL_FILE lets pipeline rehearsals use a non-test file; the report records which file was read.
    default_path = ROOT / "data" / "processed" / "test_flagged.parquet"
    test_path = Path(os.environ.get("SAFEURL_EVAL_FILE", default_path))
    pf = pq.ParquetFile(test_path)
    total = pf.metadata.num_rows if limit is None else min(limit, pf.metadata.num_rows)
    columns = {k: [] for k in ("row_id", "label", "source", "url_in_train", "domain_in_train", "has_path")}
    probs = {m: [] for m in frozen}
    score_seconds = {m: 0.0 for m in frozen}
    prep_seconds = 0.0
    latency_urls: list[str] = []
    need_numeric = any(m["backend"].kind != "char" for m in frozen.values())
    need_chars = any(m["backend"].kind != "numeric" for m in frozen.values())
    workers = load_config("training")["workers"]
    done = 0
    for batch in pf.iter_batches(batch_size=CHUNK):
        frame = batch.to_pandas()
        if limit is not None:
            frame = frame.iloc[: total - done]
        urls = frame["url"].tolist()
        if not latency_urls:
            step = max(1, len(urls) // LATENCY_SAMPLES)
            latency_urls = urls[::step][:LATENCY_SAMPLES]
        start = time.perf_counter()
        inputs = {}
        if need_numeric:
            inputs["X"] = data.preprocessor.transform_matrix(*extract_matrix(urls, workers=workers))
        if need_chars:
            inputs["seq"] = data.tokenizer.encode(urls)
        prep_seconds += time.perf_counter() - start
        for model_id, model in frozen.items():
            kind = model["backend"].kind
            chosen = {k: v for k, v in inputs.items()
                      if (k == "X" and kind != "char") or (k == "seq" and kind != "numeric")}
            start = time.perf_counter()
            scores = model["backend"].score(chosen)
            score_seconds[model_id] += time.perf_counter() - start
            probs[model_id].append(model["calibrator"].transform(scores).astype(np.float32))
        for key in ("row_id", "label", "source", "url_in_train", "domain_in_train"):
            columns[key].append(frame[key].to_numpy())
        columns["has_path"].append(np.array([("/" in u or "?" in u or "#" in u) for u in urls]))
        done += len(frame)
        print(f"scored {done:,}/{total:,}", flush=True)
        if done >= total:
            break

    table = {k: np.concatenate(v) for k, v in columns.items()}
    table["source"] = table["source"].astype(str)
    y = table["label"].astype(np.int8)
    test_fingerprint = file_fingerprint(resolve_paths()["test_csv"])
    metrics_dir, pred_dir = paths.evaluation / "metrics", paths.evaluation / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    all_probs = {m: np.concatenate(v) for m, v in probs.items()}

    for model_id, model in frozen.items():
        prob = all_probs[model_id]
        threshold = model["calib"]["threshold"]["threshold"]
        meta = model["meta"]
        report = {
            "model_id": model_id, "display_name": DISPLAY_NAMES[model_id], "status": "evaluated",
            "model_version": meta["version"], "artifact_sha256": meta["artifact_sha256"],
            "evaluated_at": now(), "evaluation_data": "official held-out test file" if test_path == default_path else str(test_path.name),
            "partial_test_run": limit is not None,
            "test_fingerprint": test_fingerprint, "train_fingerprint": meta["dataset_fingerprint"],
            "threshold": threshold, "calibration_method": model["calib"]["calibrator"]["method"],
            "subsets": subset_report(y, prob, threshold, table),
            **breakdowns(y, prob, threshold, table),
            "curves": curves(y, prob),
            "reliability": reliability_bins(y, prob),
            "train_accuracy": model["calib"]["train_metrics"]["accuracy"],
            "validation_accuracy": model["calib"]["validation_metrics"]["accuracy"],
            "training_samples": meta["sample_counts"]["train"],
            "training_seconds": meta["training_seconds"],
            "artifact_bytes": meta["artifact_bytes"],
            "performance": {
                "cold_load_seconds": round(model["load_seconds"], 4),
                "single_url_latency": latency(model, latency_urls),
                "batch_inference_urls_per_second": float(done / score_seconds[model_id]),
                "shared_preprocessing_urls_per_second": float(done / prep_seconds),
                "hardware": hardware(),
                "conditions": "single process on the CPU; imports excluded from the load time",
            },
        }
        (metrics_dir / f"{model_id}.json").write_text(json.dumps(report, indent=1))
        pq.write_table(pa.table({"row_id": table["row_id"], "label": y, "malicious_probability": prob}),
                       pred_dir / f"{model_id}.parquet", compression="zstd")
        official = report["subsets"]["official"]
        print(f"[{model_id}] test acc={official['accuracy']:.4f} recall={official['recall']:.4f} "
              f"macroF1={official['macro_f1']:.4f}", flush=True)
        set_run(profile, f"evaluate:{model_id}", "Completed", test_rows=int(done))

    ensemble_path = paths.models / "ensemble.json"
    if ensemble_path.exists() and models is None:
        spec = json.loads(ensemble_path.read_text())
        if all(m in all_probs and frozen[m]["meta"]["artifact_sha256"] == spec["artifact_sha256"][m]
               for m in spec["weights"]):
            prob = soft_vote({m: all_probs[m] for m in spec["weights"]}, spec["weights"])
            report = {
                "model_id": "ensemble", "display_name": "Soft-voting ensemble", "status": "evaluated",
                "members": spec["weights"], "threshold": spec["threshold"], "evaluated_at": now(),
                "test_fingerprint": test_fingerprint, "partial_test_run": limit is not None,
                "subsets": subset_report(y, prob, spec["threshold"], table),
                **breakdowns(y, prob, spec["threshold"], table),
                "curves": curves(y, prob), "reliability": reliability_bins(y, prob),
                "validation_accuracy": spec["validation_metrics"]["accuracy"],
            }
            (metrics_dir / "ensemble.json").write_text(json.dumps(report, indent=1))
    build_registry(profile)
    from evaluation.compare_models import compare
    compare(profile)
    log_event("evaluated", profile=profile, models=list(frozen), rows=int(done))
    return {"rows": int(done), "models": list(frozen)}


def cli_test(model_id: str) -> None:
    ap = argparse.ArgumentParser(description=f"Evaluate the saved {DISPLAY_NAMES[model_id]}")
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    ap.add_argument("--limit", type=int, help="only the first N test rows (quick check; marked as partial)")
    args = ap.parse_args()
    try:
        evaluate(args.profile, [model_id], args.limit)
    except RuntimeError as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    evaluate(args.profile, args.models, args.limit)
