"""Check (or report on) the computing environment.  python -m scripts.setup_environment --check"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys

from preprocessing.data_loader import ROOT, resolve_paths

PACKAGES = ["tensorflow", "keras", "numpy", "pandas", "pyarrow", "duckdb", "scikit-learn", "xgboost", "shap",
            "joblib", "matplotlib", "seaborn", "tldextract", "fastapi", "uvicorn", "pydantic", "sqlalchemy",
            "pytest"]


def version_of(command: str) -> str | None:
    if not shutil.which(command):
        return None
    try:
        return subprocess.check_output([command, "--version"], text=True, timeout=15).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def memory_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def inspect() -> dict:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = None
    import tensorflow as tf
    gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    return {
        "operating_system": f"{platform.system()} {platform.release()}", "architecture": platform.machine(),
        "python": platform.python_version(), "cpu_cores": os.cpu_count(), "memory_gb": memory_gb(),
        "free_disk_gb": round(shutil.disk_usage(ROOT).free / 2**30, 1),
        "tensorflow_gpus": gpus, "accelerator": "GPU" if gpus else "CPU only",
        "node": version_of("node"), "npm": version_of("npm"),
        "packages": packages,
        "datasets": {k: v.exists() for k, v in resolve_paths().items() if k.endswith("csv")},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="exit with an error if a requirement is missing")
    args = ap.parse_args()
    info = inspect()
    out = ROOT / "evaluation" / "reports" / "environment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    missing = [k for k, v in info["packages"].items() if v is None]
    if args.check and (missing or sys.version_info < (3, 10)):
        raise SystemExit(f"Missing requirements: {missing or 'Python 3.10+'}")
