"""Train several models in separate processes so that one failure cannot stop the others.

Usage: python -m training.train_all --profile development [--models cnn bilstm] [--force]
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from preprocessing.data_loader import ROOT
from training.training_utils import ALL_MODELS, MANDATORY_MODELS, prepare_data


def train_models(profile: str, models: list[str], force: bool = False, seed: int | None = None,
                 resume: bool = True) -> dict[str, str]:
    prepare_data(profile)
    results = {}
    log_dir = ROOT / "logs" / "training"
    log_dir.mkdir(parents=True, exist_ok=True)
    for model_id in models:
        cmd = [sys.executable, "-u", "-m", f"models.{model_id}.train", "--profile", profile]
        cmd += ["--force"] if force else []
        cmd += ["--seed", str(seed)] if seed is not None else []
        cmd += [] if resume else ["--no-resume"]
        log = log_dir / f"{profile}_{model_id}.log"
        print(f"==> {model_id} (log: {log.relative_to(ROOT)})", flush=True)
        with open(log, "w", encoding="utf-8") as fh:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                fh.write(line)
                fh.flush()
                if line.lstrip().startswith("[") or "val_pr_auc" in line:
                    print("   " + line.rstrip()[:200], flush=True)
            results[model_id] = "completed" if proc.wait() == 0 else f"failed (exit {proc.returncode})"
        print(f"<== {model_id}: {results[model_id]}", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="smoke", choices=["smoke", "development", "full"])
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS)
    ap.add_argument("--include-optional", action="store_true", help="also train the dual-input hybrid")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    models = args.models or list(ALL_MODELS if args.include_optional else MANDATORY_MODELS)
    results = train_models(args.profile, models, args.force, args.seed, not args.no_resume)
    print(results)
    raise SystemExit(0 if all(v == "completed" for v in results.values()) else 1)


if __name__ == "__main__":
    main()
