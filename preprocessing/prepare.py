"""Run cleaning, deduplication, partitioning and test-overlap flagging.

Usage: python -m preprocessing.prepare [--force]
"""
from __future__ import annotations

import argparse
import json
import time

from .data_cleaner import clean_parquet
from .data_loader import ROOT, csv_to_parquet, load_config, resolve_paths
from .split_dataset import build_pool, flag_test_overlap

SUMMARY = ROOT / "evaluation" / "reports" / "preparation_summary.json"


def run(force: bool = False) -> dict:
    cfg, paths = load_config("training"), resolve_paths()
    processed = ROOT / "data" / "processed"
    outputs = [processed / n for n in ("train_clean.parquet", "train_pool.parquet",
                                       "test_clean.parquet", "test_flagged.parquet")]
    if SUMMARY.exists() and all(p.exists() for p in outputs) and not force:
        return json.loads(SUMMARY.read_text())
    clean_train, pool, clean_test, flagged = outputs
    summary = {}
    for split, target in (("train", clean_train), ("test", clean_test)):
        start = time.time()
        csv_to_parquet(paths[f"{split}_csv"], paths[f"{split}_parquet"])
        summary[f"{split}_cleaning"] = clean_parquet(paths[f"{split}_parquet"], target, workers=cfg["workers"])
        print(f"cleaned {split} in {time.time() - start:.0f}s: {summary[f'{split}_cleaning']}", flush=True)
    summary["training_pool"] = build_pool(clean_train, pool, cfg["seed"], cfg["split_fractions"])
    print("training pool built", flush=True)
    summary["test_overlap"] = flag_test_overlap(clean_train, clean_test, flagged)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    print(json.dumps(run(ap.parse_args().force), indent=2))
