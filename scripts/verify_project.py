"""Verify the project against its acceptance criteria and write docs/FINAL_VERIFICATION_REPORT.md.

    python -m scripts.verify_project --profile development [--run-tests]
Every status below is computed from files and live calls; nothing is asserted by hand.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone

from preprocessing.data_loader import ROOT
from training.experiment_tracker import read_status
from training.runner import file_sha256
from training.training_utils import ALL_MODELS, DISPLAY_NAMES, MANDATORY_MODELS, profile_paths

TEST_LOG = ROOT / "evaluation" / "reports" / "test_results.json"


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def run_tests() -> dict:
    """Run pytest and the frontend tests; save the real summaries."""
    results = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    commands = {"backend (pytest)": ([sys.executable, "-m", "pytest", "-v", "-rs", "-p", "no:cacheprovider",
                                      "-W", "ignore::Warning"], ROOT)}
    if (ROOT / "frontend" / "node_modules").exists():
        commands["frontend (vitest)"] = (["npx", "vitest", "run"], ROOT / "frontend")
        commands["frontend typecheck and build"] = (["npm", "run", "build"], ROOT / "frontend")
    for name, (command, cwd) in commands.items():
        proc = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        text = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout + proc.stderr)
        (logs / f"tests_{name.split()[0]}_{name.split()[-1].strip('()')}.log").write_text(text)
        counts = {}
        lines = [ln for ln in text.splitlines() if re.search(r"\b(passed|failed|skipped)\b", ln)]
        if name.startswith("backend") and lines:
            summary = lines[-1]
        else:
            summary = next((ln for ln in lines if ln.strip().startswith("Tests")), "")
        for key in ("passed", "failed", "skipped"):
            found = re.search(rf"(\d+) {key}", summary)
            counts[key] = int(found.group(1)) if found else 0
        counts["total"] = sum(counts.values())
        skipped = [ln.strip() for ln in text.splitlines() if ln.startswith("SKIPPED")]
        results[name] = {"exit_code": proc.returncode, **counts, "skip_reasons": skipped}
    TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
    TEST_LOG.write_text(json.dumps(results, indent=2))
    return results


def live_api_check(profile: str) -> tuple[bool, str]:
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    app = create_app(Settings(profile=profile, database_url="sqlite://", history_enabled=False,
                              rate_limit_per_minute=0, preload_default_model=False))
    with TestClient(app) as client:
        body = client.post("/api/predict/all", json={"url": "https://example.com/index.html"})
        if body.status_code != 200:
            return False, f"predict/all returned {body.status_code}"
        ran = sum(r["available"] for r in body.json()["results"])
        explain = client.post("/api/explain", json={"url": "https://example.com/a", "model_id": "cnn_bilstm"})
        bad = client.post("/api/predict", json={"url": "ftp://example.com"})
    ok = ran >= len(MANDATORY_MODELS) and explain.status_code == 200 and bad.status_code == 422
    return ok, f"{ran} models answered; explain {explain.status_code}; unsupported scheme {bad.status_code}"


def verify(profile: str) -> list[tuple[str, bool, str]]:
    paths = profile_paths(profile)
    checks: list[tuple[str, bool, str]] = []
    add = lambda name, ok, note="": checks.append((name, bool(ok), note))
    audit = read(ROOT / "evaluation" / "reports" / "dataset_audit.json")
    prep = read(ROOT / "evaluation" / "reports" / "preparation_summary.json")
    add("Research paper analysed", (ROOT / "docs" / "RESEARCH_ANALYSIS.md").exists())
    add("Both datasets inspected", audit and audit["train"]["rows"] and audit["test"]["rows"],
        audit and f"{audit['train']['rows']:,} train / {audit['test']['rows']:,} test rows")
    add("Schema and label mapping verified", audit and set(audit["train"]["labels"]) == {"0", "1"})
    add("Leakage prevention in place", prep and prep["training_pool"]["domains_in_multiple_partitions"] == 0,
        "domain-disjoint partitions")
    registry = read(paths.registry) or {"models": {}}
    for model_id in ALL_MODELS:
        meta = read(paths.metadata(model_id))
        artifact = paths.model_artifact(model_id)
        genuine = meta and artifact.exists() and file_sha256(artifact) == meta["artifact_sha256"]
        report = read(paths.evaluation / "metrics" / f"{model_id}.json")
        evaluated = genuine and report and report["artifact_sha256"] == meta["artifact_sha256"] \
            and not report["partial_test_run"]
        optional = " (optional)" if model_id not in MANDATORY_MODELS else ""
        add(f"{DISPLAY_NAMES[model_id]}{optional}: trained artifact and full test evaluation",
            evaluated and registry["models"].get(model_id, {}).get("available"),
            f"trained={bool(genuine)}, evaluated={bool(evaluated)}")
    counts = set()
    for model_id in ALL_MODELS:
        report = read(paths.evaluation / "metrics" / f"{model_id}.json")
        if report:
            counts.add((report["test_fingerprint"], report["subsets"]["official"]["samples"]))
    add("Primary comparison uses identical test records", len(counts) == 1, str(sorted(counts)))
    add("Evaluation graphs generated", any((paths.evaluation / "plots" / "comparison").glob("*.png")))
    add("Explanations generated", any((paths.evaluation / "reports" / "explanations").glob("*.json")))
    try:
        ok, note = live_api_check(profile)
    except Exception as exc:  # report the failure instead of crashing the verification
        ok, note = False, f"{type(exc).__name__}: {exc}"
    add("API loads saved models, predicts, explains and rejects bad input", ok, note)
    tests = read(TEST_LOG)
    if tests:
        suites = {k: v for k, v in tests.items() if isinstance(v, dict)}
        add("Automated tests pass", all(v["exit_code"] == 0 for v in suites.values()),
            "; ".join(f"{k}: {v['passed']} passed, {v['failed']} failed, {v['skipped']} skipped"
                      for k, v in suites.items()))
    else:
        add("Automated tests executed", False, "run with --run-tests")
    docs = ["RESEARCH_ANALYSIS", "DATASET_DESCRIPTION", "DATASET_AUDIT", "FEATURE_DICTIONARY",
            "MODEL_ARCHITECTURES", "METHODOLOGY", "RESULTS_AND_DISCUSSION", "API_DOCUMENTATION",
            "DEVELOPMENT_PROGRESS", "DEPLOYMENT_GUIDE", "PROJECT_LIMITATIONS", "VIVA_PREPARATION"]
    missing = [d for d in docs if not (ROOT / "docs" / f"{d}.md").exists()]
    add("Documentation complete", not missing and (ROOT / "README.md").exists(), ", ".join(missing))
    return checks


def write_report(profile: str, checks) -> None:
    paths = profile_paths(profile)
    comparison = read(paths.evaluation / "metrics" / "model_comparison.json")
    manifest = read(ROOT / "data" / "splits" / profile / "manifest.json")
    production = read(paths.models / "production.json")
    env = read(ROOT / "evaluation" / "reports" / "environment.json")
    lines = ["# Final verification report", "",
             f"*Generated by `python -m scripts.verify_project --profile {profile}` on "
             f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.*", "", "## Acceptance checks", "",
             "| Check | Result | Evidence |", "|---|---|---|"]
    lines += [f"| {name} | {'PASS' if ok else '**NOT MET**'} | {str(note or '').replace('|', '/')} |"
              for name, ok, note in checks]
    if manifest:
        lines += ["", "## Sample counts", "", "| Partition | Rows | Benign | Malicious |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['rows']:,} | {v['benign']:,} | {v['malicious']:,} |"
                  for k, v in manifest["partitions"].items()]
    if comparison:
        lines += ["", "## Model performance (official test file)", "",
                  "| Model | Test rows | Accuracy | Precision | Recall | Macro F1 | Unseen-domain macro F1 | FPR |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['model']} | {r['test_samples']:,} | {r['test_accuracy']:.4f} | {r['precision']:.4f} | "
                  f"{r['recall']:.4f} | {r['macro_f1']:.4f} | {r['domain_controlled_macro_f1']:.4f} | "
                  f"{r['false_positive_rate']:.4f} |" if r["status"] == "evaluated" else
                  f"| {r['model']} | pending | | | | | | |" for r in comparison["rows"]]
    if production:
        lines += ["", f"**Default production model:** `{production['model_id']}` - {production['reason']}."]
    tests = read(TEST_LOG)
    if tests:
        lines += ["", "## Automated tests", "", f"Run at {tests['run_at']}.", "",
                  "| Suite | Total | Passed | Failed | Skipped |", "|---|---|---|---|---|"]
        lines += [f"| {k} | {v['total']} | {v['passed']} | {v['failed']} | {v['skipped']} |"
                  for k, v in tests.items() if isinstance(v, dict)]
    phases = read_status().get("phases", {})
    if phases:
        lines += ["", "## Phases", "", "| # | Phase | Status |", "|---|---|---|"]
        lines += [f"| {int(k)} | {v['name']} | {v['status']} |" for k, v in sorted(phases.items())]
    if env:
        lines += ["", "## Environment", "", f"{env['operating_system']} {env['architecture']}, Python {env['python']}, "
                  f"{env['cpu_cores']} CPU cores, {env['memory_gb']} GB RAM, {env['accelerator']}."]
    notes = ROOT / "docs" / "_verification_notes.md"
    if notes.exists():
        lines += ["", notes.read_text().rstrip()]
    (ROOT / "docs" / "FINAL_VERIFICATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    ap.add_argument("--run-tests", action="store_true")
    args = ap.parse_args()
    if args.run_tests:
        print(json.dumps(run_tests(), indent=2))
    results = verify(args.profile)
    write_report(args.profile, results)
    for name, ok, note in results:
        print(f"[{'PASS' if ok else 'MISS'}] {name} {note or ''}")
    raise SystemExit(0 if all(ok for name, ok, _ in results if "(optional)" not in name) else 1)
