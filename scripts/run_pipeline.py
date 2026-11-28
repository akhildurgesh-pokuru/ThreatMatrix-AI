"""Master orchestration of the whole machine-learning workflow.

    python -m scripts.run_pipeline --profile smoke
    python -m scripts.run_pipeline --profile development --include-optional --final-eval

Test data is only touched with --final-eval, after calibration and thresholds are frozen.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from preprocessing.data_loader import ROOT
from training.experiment_tracker import log_event, set_run
from training.training_utils import ALL_MODELS, MANDATORY_MODELS

STAGES = ["environment", "convert", "audit", "prepare", "train", "finalize", "evaluate", "explain", "plots",
          "docs", "verify"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="smoke", choices=["smoke", "development", "full"])
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS, help="train only these models")
    ap.add_argument("--train-csv", help="path of the training CSV")
    ap.add_argument("--test-csv", help="path of the test CSV")
    ap.add_argument("--artifact-dir", help="write artifacts and evaluation results here")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--cpu", action="store_true", help="hide GPUs from TensorFlow")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--force", action="store_true", help="retrain even if matching artifacts exist")
    ap.add_argument("--final-eval", action="store_true", help="run the held-out test evaluation")
    ap.add_argument("--include-optional", action="store_true", help="include the dual-input hybrid")
    ap.add_argument("--skip", nargs="+", choices=STAGES, default=[])
    args = ap.parse_args()
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL=os.environ.get("TF_CPP_MIN_LOG_LEVEL", "2"))
    for value, key in ((args.train_csv, "SAFEURL_TRAIN_CSV"), (args.test_csv, "SAFEURL_TEST_CSV"),
                       (args.artifact_dir, "SAFEURL_ARTIFACT_ROOT")):
        if value:
            env[key] = os.path.abspath(value)
    if args.cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    models = args.models or list(ALL_MODELS if args.include_optional else MANDATORY_MODELS)
    train = ["-m", "training.train_all", "--profile", args.profile, "--models", *models]
    train += ["--force"] if args.force else []
    train += ["--seed", str(args.seed)] if args.seed is not None else []
    train += ["--no-resume"] if args.no_resume else []
    commands = {
        "environment": ["-m", "scripts.setup_environment", "--check"],
        "convert": ["scripts/convert_to_parquet.py"],
        "audit": ["-m", "preprocessing.data_audit"],
        "prepare": ["-c", f"from training.training_utils import prepare_data; prepare_data('{args.profile}')"],
        "train": train,
        "finalize": ["-m", "training.finalize", "--profile", args.profile],
        "evaluate": ["-m", "evaluation.evaluate_all", "--profile", args.profile],
        "explain": ["-m", "explainability.generate_global", "--profile", args.profile],
        "plots": ["-m", "evaluation.visualization", "--profile", args.profile],
        "docs": ["-m", "scripts.generate_docs", "--profile", args.profile],
        "verify": ["-m", "scripts.verify_project", "--profile", args.profile],
    }
    results, blocked = {}, None
    needs_eval = {"plots", "docs"}
    for stage in STAGES:
        if stage in args.skip:
            results[stage] = "skipped (requested)"
        elif stage == "evaluate" and not args.final_eval:
            results[stage] = "skipped (use --final-eval)"
        elif stage in needs_eval and not args.final_eval:
            results[stage] = "skipped (needs evaluation results)"
        elif blocked:
            results[stage] = f"blocked by failed stage '{blocked}'"
        else:
            print(f"\n######## {stage} ########", flush=True)
            code = subprocess.call([sys.executable, "-u", *commands[stage]], cwd=ROOT, env=env)
            results[stage] = "completed" if code == 0 else f"failed (exit {code})"
            set_run(args.profile, f"stage:{stage}", "Completed" if code == 0 else "Failed")
            log_event("stage", profile=args.profile, stage=stage, exit_code=code)
            # A failed model does not stop the others; finalisation uses whatever trained successfully.
            if code != 0 and stage not in ("environment", "audit", "train", "explain", "plots", "docs", "verify"):
                blocked = stage
    print("\nPipeline summary")
    for stage, result in results.items():
        print(f"  {stage:12s} {result}")
    raise SystemExit(1 if any(r.startswith(("failed", "blocked")) for r in results.values()) else 0)


if __name__ == "__main__":
    main()
