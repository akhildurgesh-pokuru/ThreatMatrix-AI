"""Offline retraining with verified labelled data: check, train a candidate, compare, promote, roll back.

Nothing here runs automatically and user-submitted URLs are never used as training data.

    python -m training.retrain check     --data new.csv
    python -m training.retrain candidate --data new.csv --name 2027-01 --models xgboost cnn_bilstm
    python -m training.retrain compare   --name 2027-01
    python -m training.retrain promote   --name 2027-01 --models xgboost
    python -m training.retrain rollback  --version <folder under artifacts/versions>
    python -m training.retrain versions

``new.csv`` needs the columns ``url`` and ``label`` (0 benign, 1 malicious) with human-verified labels.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from preprocessing.data_cleaner import clean_records
from preprocessing.data_loader import ROOT, load_config
from preprocessing.feature_extractor import extract_matrix
from preprocessing.split_dataset import partition_case
from training.drift import drift_report
from training.training_utils import ALL_MODELS, prepare_data, profile_paths

VERSIONS = ROOT / "artifacts" / "versions"
MIN_GAIN = 0.001


def load_new(path: str) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path)
    missing = {"url", "label"} - set(frame.columns)
    if missing:
        raise SystemExit(f"New data is missing column(s): {', '.join(sorted(missing))}")
    if "source" not in frame:
        frame["source"] = "new"
    out, dropped = clean_records(frame.url.tolist(), frame.label.tolist(), frame.source.tolist(), 0)
    clean = pd.DataFrame(out)
    conflicts = clean.groupby("url").label.nunique()
    bad = set(conflicts[conflicts > 1].index)
    deduped = clean[~clean.url.isin(bad)].drop_duplicates("url")
    report = {"input_rows": len(frame), "dropped_invalid": dict(dropped),
              "conflicting_urls_removed": len(bad), "duplicates_removed": int(len(clean[~clean.url.isin(bad)]) - len(deduped)),
              "usable_rows": len(deduped),
              "class_counts": {str(k): int(v) for k, v in deduped.label.value_counts().items()}}
    return deduped.reset_index(drop=True), report


def check(args) -> dict:
    frame, report = load_new(args.data)
    data = prepare_data(args.profile)
    matrix = data.preprocessor.transform_matrix(*extract_matrix(frame.url.tolist()))
    n = len(data.preprocessor.base_features_)
    report["drift"] = drift_report(data.X["train"][:, :n], matrix[:, :n], data.preprocessor.base_features_,
                                   data.y["train"], frame.label.to_numpy())
    report["already_in_training"] = int(frame.url.isin(set(data.urls["train"])).sum())
    out = ROOT / "evaluation" / "reports" / "drift_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "drift"}, indent=2))
    print(f"drifted features: {report['drift']['major']} major, {report['drift']['moderate']} moderate -> {out}")
    return report


def candidate(args) -> None:
    """Build a candidate profile whose training partition adds the new rows; validation stays unchanged."""
    from training.train_all import train_models
    from training.finalize import finalize
    frame, report = load_new(args.data)
    if len(frame) == 0 or frame.label.nunique() < 1:
        raise SystemExit("No usable rows.")
    base = ROOT / "data" / "splits" / args.profile
    name = f"candidate_{args.name}"
    target = ROOT / "data" / "splits" / name
    target.mkdir(parents=True, exist_ok=True)
    import duckdb
    con = duckdb.connect()
    con.register("new_rows", frame)
    cfg = load_config("training")
    train_only = con.execute(
        f"SELECT row_id, url, label::TINYINT AS label, source, domain FROM new_rows WHERE "
        f"{partition_case('domain', cfg['seed'], cfg['split_fractions'])} = 'train'").df()
    train = pd.concat([pd.read_parquet(base / "train.parquet"), train_only]).drop_duplicates("url")
    train.to_parquet(target / "train.parquet", index=False)
    for partition in ("validation", "calibration"):
        shutil.copy2(base / f"{partition}.parquet", target / f"{partition}.parquet")
    manifest = json.loads((base / "manifest.json").read_text())
    manifest.update(profile=name, split_id=f"{manifest['split_id']}+{len(train_only)}-{args.name}",
                    new_data={**report, "rows_added_to_training": len(train_only)})
    manifest["partitions"]["train"].update(rows=len(train), malicious=int(train.label.sum()),
                                           benign=int((train.label == 0).sum()))
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2))
    config = load_config(args.profile)
    config["name"] = name
    import yaml
    (ROOT / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(config))
    # The candidate keeps its own artifacts; production files are not touched.
    train_models(name, args.models, force=True)
    finalize(name, None)


def compare(args) -> dict:
    name = f"candidate_{args.name}"
    current, new = profile_paths(args.profile), profile_paths(name)
    rows = []
    for model_id in ALL_MODELS:
        a = current.models / f"{model_id}.calibration.json"
        b = new.models / f"{model_id}.calibration.json"
        if a.exists() and b.exists():
            old = json.loads(a.read_text())["validation_metrics"]["macro_f1"]
            cand = json.loads(b.read_text())["validation_metrics"]["macro_f1"]
            rows.append({"model_id": model_id, "current_macro_f1": old, "candidate_macro_f1": cand,
                         "gain": cand - old, "eligible": cand - old >= MIN_GAIN})
    result = {"candidate": name, "criterion": f"validation macro F1 gain >= {MIN_GAIN} on the same validation rows",
              "models": rows}
    (new.artifacts / "comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def snapshot(profile: str, reason: str) -> str:
    paths = profile_paths(profile)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    target = VERSIONS / version
    for folder in ("trained_models", "preprocessors", "tokenizers"):
        shutil.copytree(paths.artifacts / folder, target / folder)
    shutil.copy2(paths.registry, target / "model_registry.json")
    (target / "reason.txt").write_text(reason)
    return version


def promote(args) -> None:
    from inference.model_registry import build_registry
    comparison = compare(args)
    eligible = {r["model_id"] for r in comparison["models"] if r["eligible"]}
    refused = [m for m in args.models if m not in eligible]
    if refused and not args.force:
        raise SystemExit(f"Not promoted: no validated improvement for {', '.join(refused)} (use --force to override).")
    current, new = profile_paths(args.profile), profile_paths(f"candidate_{args.name}")
    for path in (new.preprocessor, new.tokenizer):
        old = current.artifacts / path.relative_to(new.artifacts)
        if old.read_bytes() != path.read_bytes():
            raise SystemExit(f"{path.name} differs from production. Promoting it would invalidate the other models; "
                             "retrain all models together instead.")
    version = snapshot(args.profile, f"before promoting {args.name}: {', '.join(args.models)}")
    for model_id in args.models:
        for file in new.models.glob(f"{model_id}.*"):
            shutil.copy2(file, current.models / file.name)
    (current.models / "ensemble.json").unlink(missing_ok=True)
    production = current.models / "production.json"
    if production.exists() and json.loads(production.read_text())["model_id"] == "ensemble":
        production.write_text(json.dumps({"model_id": args.models[0], "reason": "ensemble reset after promotion"}))
    build_registry(args.profile)
    print(f"Promoted {args.models}. Previous state saved as version {version}.")


def rollback(args) -> None:
    source = VERSIONS / args.version
    if not source.is_dir():
        raise SystemExit(f"Unknown version: {args.version}")
    paths = profile_paths(args.profile)
    saved = snapshot(args.profile, f"before rollback to {args.version}")
    for folder in ("trained_models", "preprocessors", "tokenizers"):
        shutil.rmtree(paths.artifacts / folder)
        shutil.copytree(source / folder, paths.artifacts / folder)
    shutil.copy2(source / "model_registry.json", paths.registry)
    print(f"Restored version {args.version}. The replaced state is version {saved}.")


def versions(_args) -> None:
    for folder in sorted(VERSIONS.glob("*")):
        print(folder.name, "-", (folder / "reason.txt").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["check", "candidate", "compare", "promote", "rollback", "versions"])
    ap.add_argument("--profile", default="development")
    ap.add_argument("--data")
    ap.add_argument("--name")
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS)
    ap.add_argument("--version")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    needs = {"check": ["data"], "candidate": ["data", "name", "models"], "compare": ["name"],
             "promote": ["name", "models"], "rollback": ["version"]}
    for field in needs.get(args.action, []):
        if not getattr(args, field):
            ap.error(f"{args.action} requires --{field}")
    {"check": check, "candidate": candidate, "compare": compare, "promote": promote,
     "rollback": rollback, "versions": versions}[args.action](args)
