"""Compute global importance, SHAP summaries and example explanations for the saved models.

Uses validation data only. Usage: python -m explainability.generate_global --profile development
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from explainability import coefficient_explainer
from explainability.common import attribution_items, describe
from explainability.explanation_service import LINEAR_MODELS, TREE_MODELS, ExplanationService
from explainability.permutation_explainer import permutation_importance
from explainability.shap_explainer import TreeShap
from inference.predictor import ModelError, Predictor
from training.experiment_tracker import Timer, now, set_run
from training.training_utils import ALL_MODELS, DISPLAY_NAMES, prepare_data

PERMUTATION_ROWS = 4000
SHAP_ROWS = {"random_forest": 200, "xgboost": 1000, "gradient_boosting": 500}
EXAMPLE_URL = "paypal.com.account-verify.example.net/login/confirm.php?id=12345"


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def bar(rows, value, title, xlabel, path, top=20):
    rows = rows[:top][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.4))
    ax.barh([r["feature"] for r in rows], [r[value] for r in rows], color="#2563eb")
    ax.set(title=title, xlabel=xlabel)
    save(fig, path)


def generate(profile: str, models=None) -> None:
    import shap
    data = prepare_data(profile)
    predictor = Predictor(profile)
    service = ExplanationService()
    out_dir = predictor.paths.evaluation / "reports" / "explanations"
    plot_dir = predictor.paths.evaluation / "plots" / "explainability"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n = len(data.y["validation"])
    perm_idx = rng.choice(n, min(PERMUTATION_ROWS, n), replace=False)
    names = data.preprocessor.feature_names_
    for model_id in models or ALL_MODELS:
        try:
            backend = predictor.load(model_id)["backend"]
        except ModelError as exc:
            print(f"[{model_id}] skipped: {exc.message}")
            continue
        report = {"model_id": model_id, "model_name": DISPLAY_NAMES[model_id], "generated_at": now(),
                  "data": "validation partition", "scope": "global (model-level) importance"}
        title = DISPLAY_NAMES[model_id]
        with Timer() as timer:
            if backend.kind in ("numeric", "dual"):
                X = data.X["validation"][perm_idx]
                extra = {"seq": data.seq["validation"][perm_idx]} if backend.kind == "dual" else None
                perm = permutation_importance(backend, X, data.y["validation"][perm_idx], names, extra=extra)
                report["permutation_importance"] = {"samples": len(perm_idx), "repeats": 3,
                                                    "metric": "drop in average precision", "features": perm}
                bar(perm, "importance", f"{title}: permutation importance", "drop in average precision",
                    plot_dir / f"{model_id}_permutation.png")
            if model_id in LINEAR_MODELS:
                coefs = coefficient_explainer.global_coefficients(backend, names)
                report["coefficients"] = coefs
                bar(coefs, "coefficient", f"{title}: standardised coefficients (positive = malicious)",
                    "coefficient", plot_dir / f"{model_id}_coefficients.png")
            if model_id in TREE_MODELS:
                explainer = TreeShap(backend)
                idx = rng.choice(n, min(SHAP_ROWS[model_id], n), replace=False)
                X = data.X["validation"][idx]
                values, _ = explainer.values(X)
                mean_abs = sorted(({"feature": nm, "importance": float(v)}
                                   for nm, v in zip(names, np.abs(values).mean(0))), key=lambda r: -r["importance"])
                report["shap"] = {"samples": len(idx), "unit": explainer.unit, "mean_absolute_shap": mean_abs}
                bar(mean_abs, "importance", f"{title}: mean |SHAP value|", explainer.unit,
                    plot_dir / f"{model_id}_shap_importance.png")
                plt.figure()
                shap.summary_plot(values, X, feature_names=names, show=False, max_display=18)
                plt.title(f"{title}: SHAP summary")
                save(plt.gcf(), plot_dir / f"{model_id}_shap_summary.png")
            meta = json.loads(predictor.paths.metadata(model_id).read_text())
            for key, label in (("feature_importance_gini", "gini"), ("feature_importance_gain", "gain")):
                if key in meta:
                    rows = sorted(({"feature": k, "importance": v} for k, v in meta[key].items()),
                                  key=lambda r: -r["importance"])
                    report[f"builtin_{label}"] = rows
                    bar(rows, "importance", f"{title}: {label} importance", label,
                        plot_dir / f"{model_id}_{label}.png")
            # One local explanation of a synthetic URL on a reserved example domain.
            example = service.explain(backend, EXAMPLE_URL, top_k=15)
            report["example_local_explanation"] = {"url": EXAMPLE_URL, **example}
            if example["features"]:
                rows = example["features"][::-1]
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.barh([f"{r['feature']}={r['value']:.3g}" for r in rows], [r["attribution"] for r in rows],
                        color=["#dc2626" if r["attribution"] > 0 else "#16a34a" for r in rows])
                ax.set(title=f"{title}: local explanation (synthetic URL)", xlabel=example.get("unit", ""))
                save(fig, plot_dir / f"{model_id}_local.png")
            if example["characters"]:
                chars = example["characters"]
                limit = max(abs(c["attribution"]) for c in chars) or 1.0
                fig, ax = plt.subplots(figsize=(max(10, 0.17 * len(chars)), 2.6))
                ax.bar(range(len(chars)), [c["attribution"] for c in chars],
                       color=["#dc2626" if c["attribution"] > 0 else "#16a34a" for c in chars])
                ax.set_xticks(range(len(chars)), [c["char"] for c in chars], fontfamily="monospace", fontsize=8)
                ax.set(title=f"{title}: character occlusion (synthetic URL)", ylabel="Δ log-odds",
                       ylim=(-limit * 1.1, limit * 1.1))
                save(fig, plot_dir / f"{model_id}_characters.png")
        report["seconds"] = round(timer.seconds, 1)
        (out_dir / f"{model_id}.json").write_text(json.dumps(report, indent=1, default=float))
        set_run(profile, f"explain:{model_id}", "Completed", seconds=report["seconds"])
        print(f"[{model_id}] explanations written in {timer.seconds:.1f}s", flush=True)


__all__ = ["generate", "attribution_items", "describe"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    ap.add_argument("--models", nargs="+", choices=ALL_MODELS)
    args = ap.parse_args()
    generate(args.profile, args.models)
