"""Convert the raw CSV files to compressed Parquet (the raw files are never modified)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.data_loader import csv_to_parquet, resolve_paths  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    paths = resolve_paths()
    for split in ("train", "test"):
        start = time.time()
        rows = csv_to_parquet(paths[f"{split}_csv"], paths[f"{split}_parquet"], force=args.force)
        print(f"{split}: {rows:,} rows in {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
