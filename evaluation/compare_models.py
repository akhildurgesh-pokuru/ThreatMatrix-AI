"""Build the comparison table and ablation summary from saved evaluation artifacts only.

Usage: python -m evaluation.compare_models --profile development
"""
from __future__ import annotations

import argparse
import csv
import json

from training.training_utils import ALL_MODELS, DISPLAY_NAMES, profile_paths

COLUMNS = ["model_id", "model", "status", "training_samples", "test_samples", "train_accuracy",
           "validation_accuracy", "test_accuracy", "precision", "recall", "f1", "macro_precision",
           "macro_recall", "macro_f1", "weighted_f1", "balanced_accuracy", "roc_auc", "average_precision",
           "pr_auc", "false_positive_rate", "false_negative_rate", "specificity",
           "url_controlled_macro_f1", "domain_controlled_macro_f1", "domain_controlled_recall",
           "domain_controlled_false_positive_rate", "threshold", "training_seconds", "median_latency_ms",
           "p95_latency_ms", "urls_per_second", "artifact_mb"]


def row_for(model_id: str, report: dict | None) -> dict:
    row = {c: None for c in COLUMNS}
    row.update(model_id=model_id, model=DISPLAY_NAMES.get(model_id, "Soft-voting ensemble"),
               status="pending" if report is None else report["status"])
    if report is None:
        return row
    official = report["subsets"]["official"]
    domain = report["subsets"]["domain_overlap_controlled"]
    perf = report.get("performance", {})
    for key in ("precision", "recall", "f1", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                "balanced_accuracy", "roc_auc", "average_precision", "pr_auc", "false_positive_rate",
                "false_negative_rate", "specificity"):
        row[key] = official[key]
    row.update(
        training_samples=report.get("training_samples"), test_samples=official["samples"],
        train_accuracy=report.get("train_accuracy"), validation_accuracy=report.get("validation_accuracy"),
        test_accuracy=official["accuracy"], threshold=report["threshold"],
        url_controlled_macro_f1=report["subsets"]["url_overlap_controlled"]["macro_f1"],
        domain_controlled_macro_f1=domain["macro_f1"], domain_controlled_recall=domain["recall"],
        domain_controlled_false_positive_rate=domain["false_positive_rate"],
        training_seconds=report.get("training_seconds"),
        median_latency_ms=perf.get("single_url_latency", {}).get("median_ms"),
        p95_latency_ms=perf.get("single_url_latency", {}).get("p95_ms"),
        urls_per_second=perf.get("batch_inference_urls_per_second"),
        artifact_mb=report["artifact_bytes"] / 1e6 if report.get("artifact_bytes") else None,
    )
    return row


def compare(profile: str) -> dict:
    paths = profile_paths(profile)
    directory = paths.evaluation / "metrics"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_id in (*ALL_MODELS, "ensemble"):
        path = directory / f"{model_id}.json"
        report = json.loads(path.read_text()) if path.exists() else None
        if model_id == "ensemble" and report is None:
            continue
        rows.append(row_for(model_id, report))
    by_id = {r["model_id"]: r for r in rows}
    ablation = [by_id[m] for m in ("cnn", "bilstm", "cnn_bilstm") if m in by_id]
    production_path = paths.models / "production.json"
    evaluated = [r for r in rows if r["status"] == "evaluated"]
    result = {
        "profile": profile, "rows": rows, "ablation": ablation,
        "default_model": json.loads(production_path.read_text()) if production_path.exists() else None,
        "best_observed_on_test": {
            metric: (max(evaluated, key=lambda r: r[metric])["model_id"] if evaluated else None)
            for metric in ("macro_f1", "domain_controlled_macro_f1", "average_precision")},
        "note": "The default model is chosen on validation data; test results are reported, not used for selection.",
    }
    (directory / "model_comparison.json").write_text(json.dumps(result, indent=1))
    with open(directory / "model_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    compare(ap.parse_args().profile)
