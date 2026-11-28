"""The common training contract used by every model's ``train.py``.

A model supplies ``fit(ctx) -> dict``; it trains, saves its artifact to
``ctx.artifact`` and returns information about the run. The runner then reloads
the *saved* artifact with the inference loader, scores the train and validation
partitions with it, and writes the metadata file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from evaluation.metrics_utils import binary_metrics
from preprocessing.data_loader import load_config
from preprocessing.feature_schema import schema_version
from training.experiment_tracker import Timer, log_event, now, set_run
from training.training_utils import (ARTIFACT_NAMES, DISPLAY_NAMES, PreparedData, balanced_class_weights,
                                     input_kind, model_config, prepare_data, profile_paths, set_seeds)


@dataclass
class TrainContext:
    model_id: str
    profile: dict
    config: dict
    data: PreparedData
    seed: int
    artifact: Path
    checkpoint_dir: Path
    class_weights: dict
    resume: bool = True

    @property
    def search_enabled(self) -> bool:
        return bool(self.profile.get("search", {}).get("enabled", False))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_signature(model_id: str, profile: dict, data: PreparedData, seed: int) -> str:
    """Identifies the inputs of a run; a different signature means the artifact is stale."""
    payload = {"model": model_config(model_id), "profile": profile, "split": data.manifest["split_id"],
               "schema": schema_version(), "tokenizer": data.tokenizer.to_dict(),
               "tlds": data.preprocessor.tlds_, "seed": seed}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def is_complete(model_id: str, profile_name: str, signature: str) -> bool:
    paths = profile_paths(profile_name)
    meta_path, artifact = paths.metadata(model_id), paths.model_artifact(model_id)
    if not (meta_path.exists() and artifact.exists()):
        return False
    meta = json.loads(meta_path.read_text())
    return meta.get("run_signature") == signature and meta.get("artifact_sha256") == file_sha256(artifact)


def train_model(model_id: str, fit: Callable[[TrainContext], dict], profile_name: str,
                force: bool = False, seed: int | None = None, resume: bool = True) -> dict:
    profile = load_config(profile_name)
    seed = load_config("training")["seed"] if seed is None else seed
    data = prepare_data(profile_name)
    paths = profile_paths(profile_name)
    signature = run_signature(model_id, profile, data, seed)
    if not force and is_complete(model_id, profile_name, signature):
        print(f"[{model_id}] already trained for this data and configuration; use --force to retrain.")
        return json.loads(paths.metadata(model_id).read_text())

    paths.models.mkdir(parents=True, exist_ok=True)
    set_seeds(seed, tensorflow=ARTIFACT_NAMES[model_id].endswith(".keras"))
    final = paths.model_artifact(model_id)
    # Train into a temporary file so that a failed run never replaces a good model.
    staging = final.with_name(f"{final.stem}.staging{final.suffix}")
    ctx = TrainContext(model_id, profile, model_config(model_id), data, seed, staging,
                       paths.checkpoints / f"{model_id}-{signature}",
                       balanced_class_weights(data.y["train"]), resume)
    set_run(profile_name, model_id, "In progress")
    log_event("train_start", model=model_id, profile=profile_name, signature=signature)
    try:
        with Timer() as timer:
            info = fit(ctx)
        if not staging.exists():
            raise RuntimeError("Training finished but no artifact was written.")
        paths.metadata(model_id).unlink(missing_ok=True)
        staging.replace(final)

        from inference.model_loader import load_backend, score_partition
        backend = load_backend(model_id, final, data.preprocessor, data.tokenizer)
        metrics = {}
        for partition in ("train", "validation"):
            scores = score_partition(backend, data, partition)
            threshold = 0.0 if backend.score_type == "margin" else 0.5
            metrics[partition] = binary_metrics(data.y[partition], scores, threshold,
                                                probabilities=backend.score_type == "probability")
    except Exception as exc:
        staging.unlink(missing_ok=True)
        set_run(profile_name, model_id, "Failed", error=f"{type(exc).__name__}: {exc}")
        log_event("train_failed", model=model_id, profile=profile_name, error=traceback.format_exc())
        raise

    meta = {
        "model_id": model_id, "display_name": DISPLAY_NAMES[model_id], "input_kind": input_kind(model_id),
        "version": f"{profile_name}-{signature[:8]}", "run_signature": signature, "profile": profile_name,
        "trained_at": now(), "seed": seed, "training_seconds": round(timer.seconds, 2),
        "split_id": data.manifest["split_id"], "dataset_fingerprint": data.manifest["train_fingerprint"],
        "feature_schema": schema_version(), "n_features": len(data.preprocessor.feature_names_),
        "sample_counts": {p: data.manifest["partitions"][p]["rows"] for p in data.manifest["partitions"]},
        "class_weights": ctx.class_weights, "artifact": final.name, "artifact_sha256": file_sha256(final),
        "artifact_bytes": final.stat().st_size,
        "metrics_at_default_threshold": metrics,
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "system": platform.system()},
        **info,
    }
    paths.metadata(model_id).write_text(json.dumps(meta, indent=2, default=float))
    set_run(profile_name, model_id, "Completed", training_seconds=meta["training_seconds"],
            validation_macro_f1=metrics["validation"]["macro_f1"])
    log_event("train_done", model=model_id, profile=profile_name, seconds=meta["training_seconds"])
    print(f"[{model_id}] trained in {timer.seconds:.1f}s | validation accuracy "
          f"{metrics['validation']['accuracy']:.4f} | macro F1 {metrics['validation']['macro_f1']:.4f}", flush=True)
    return meta


def run_cli(model_id: str, fit: Callable[[TrainContext], dict]) -> None:
    ap = argparse.ArgumentParser(description=f"Train {DISPLAY_NAMES[model_id]}")
    ap.add_argument("--profile", default="smoke", choices=["smoke", "development", "full"])
    ap.add_argument("--force", action="store_true", help="retrain even if a matching artifact exists")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-resume", action="store_true", help="ignore deep-learning checkpoints")
    args = ap.parse_args()
    try:
        train_model(model_id, fit, args.profile, args.force, args.seed, not args.no_resume)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[{model_id}] training failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
