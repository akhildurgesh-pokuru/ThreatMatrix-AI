"""Zip the source code (no data, models or environments) for Google Colab or Kaggle."""
from __future__ import annotations

import zipfile

from preprocessing.data_loader import ROOT

FOLDERS = ["preprocessing", "training", "models", "evaluation", "explainability", "inference", "backend",
           "scripts", "configs", "tests"]
FILES = ["requirements.txt", "requirements-ml.txt", "requirements-dev.txt", "pyproject.toml"]
SKIP = {"__pycache__", "metrics", "plots", "predictions", "reports", "profiles"}

if __name__ == "__main__":
    target = ROOT / "safeurl_src.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in FOLDERS:
            for path in (ROOT / folder).rglob("*"):
                if path.is_file() and not SKIP & set(path.relative_to(ROOT).parts):
                    zf.write(path, path.relative_to(ROOT))
        for name in FILES:
            zf.write(ROOT / name, name)
    print(f"{target} ({target.stat().st_size / 1e6:.2f} MB)")
