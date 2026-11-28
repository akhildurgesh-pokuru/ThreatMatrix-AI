"""Plots drawn from saved evaluation artifacts only.

Usage: python -m evaluation.visualization --profile development
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from training.training_utils import ALL_MODELS, DISPLAY_NAMES, prepare_data, profile_paths

SHORT = {"logistic_regression": "LogReg", "random_forest": "RandForest", "svm": "SVM", "xgboost": "XGBoost",
         "gradient_boosting": "HistGB", "mlp": "MLP", "cnn": "CNN", "bilstm": "BiLSTM",
         "cnn_bilstm": "CNN+BiLSTM", "dual_input_hybrid": "Dual", "ensemble": "Ensemble"}


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def comparison_bar(rows, column, title, path, ylabel=None, log=False, zoom=True):
    rows = [r for r in rows if r.get(column) is not None]
    if not rows:
        return
    values = [r[column] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bars = ax.bar([SHORT[r["model_id"]] for r in rows], values,
                  color=["#7c3aed" if r["model_id"] == "cnn_bilstm" else "#2563eb" for r in rows])
    ax.bar_label(bars, fmt="%.4g" if max(values) > 1 else "%.4f", fontsize=8)
    ax.set(title=title, ylabel=ylabel or column)
    if log:
        ax.set_yscale("log")
    elif zoom and 0 < min(values) and max(values) <= 1 and min(values) > 0.5:
        ax.set_ylim(max(0, min(values) - 0.05), min(1.0, max(values) + 0.02))
        ax.set_title(title + " (truncated axis)")
    ax.tick_params(axis="x", rotation=25)
    save(fig, path)


def layer_diagram(meta, path):
    layers = meta.get("layers") or []
    fig, ax = plt.subplots(figsize=(7, 0.62 * len(layers) + 0.6))
    for i, layer in enumerate(layers):
        y = len(layers) - i
        ax.text(0.5, y, f"{layer['type']}  {layer['output_shape']}  |  {layer['parameters']:,} params",
                ha="center", va="center", fontsize=9,
                bbox={"boxstyle": "round,pad=0.5", "fc": "#eff6ff", "ec": "#2563eb"})
        if i < len(layers) - 1:
            ax.annotate("", xy=(0.5, y - 0.68), xytext=(0.5, y - 0.32), arrowprops={"arrowstyle": "->"})
    ax.set(xlim=(0, 1), ylim=(0.4, len(layers) + 0.6), title=f"{meta['display_name']} architecture")
    ax.axis("off")
    save(fig, path)


def embeddings_tsne(profile, model_id, path, samples=2000):
    import keras
    from sklearn.manifold import TSNE

    import preprocessing.keras_layers  # noqa: F401 - custom layer registration
    paths, data = profile_paths(profile), prepare_data(profile)
    if not paths.model_artifact(model_id).exists():
        return
    model = keras.models.load_model(paths.model_artifact(model_id), compile=False)
    rep = keras.Model(model.inputs, model.get_layer("representation").output)
    idx = np.random.default_rng(42).choice(len(data.y["validation"]), min(samples, len(data.y["validation"])),
                                           replace=False)
    vectors = rep.predict(data.seq["validation"][idx].astype("int32"), verbose=0, batch_size=512)
    points = TSNE(n_components=2, random_state=42, init="pca", perplexity=30).fit_transform(vectors)
    y = data.y["validation"][idx]
    fig, ax = plt.subplots(figsize=(7, 6))
    for label, name, colour in ((0, "benign", "#16a34a"), (1, "malicious", "#dc2626")):
        ax.scatter(*points[y == label].T, s=5, alpha=0.6, c=colour, label=name)
    ax.legend()
    ax.set_title(f"t-SNE of {DISPLAY_NAMES[model_id]} representations ({len(idx):,} validation URLs)")
    save(fig, path)


def generate(profile: str, tsne: bool = True) -> None:
    paths = profile_paths(profile)
    metrics, plots = paths.evaluation / "metrics", paths.evaluation / "plots"
    comparison = json.loads((metrics / "model_comparison.json").read_text())
    rows = comparison["rows"]
    out = plots / "comparison"
    for column, title in (
        ("train_accuracy", "Training accuracy"), ("validation_accuracy", "Validation accuracy"),
        ("test_accuracy", "Test accuracy"), ("precision", "Malicious precision (test)"),
        ("recall", "Malicious recall (test)"), ("f1", "Malicious F1 (test)"), ("macro_f1", "Macro F1 (test)"),
        ("balanced_accuracy", "Balanced accuracy (test)"),
        ("domain_controlled_macro_f1", "Macro F1 on unseen domains (test)")):
        comparison_bar(rows, column, title, out / f"{column}.png")
    comparison_bar(rows, "false_positive_rate", "False-positive rate (test)", out / "false_positive_rate.png")
    comparison_bar(rows, "false_negative_rate", "False-negative rate (test)", out / "false_negative_rate.png")
    comparison_bar(rows, "training_seconds", "Training duration", out / "training_seconds.png", "seconds", log=True)
    comparison_bar(rows, "median_latency_ms", "Median single-URL latency", out / "latency.png", "ms", log=True)
    comparison_bar(rows, "artifact_mb", "Artifact size", out / "artifact_size.png", "MB", log=True)

    reports = {m: json.loads((metrics / f"{m}.json").read_text())
               for m in (*ALL_MODELS, "ensemble") if (metrics / f"{m}.json").exists()}
    for kind, labels in (("roc", ("False-positive rate", "True-positive rate")), ("pr", ("Recall", "Precision"))):
        fig, ax = plt.subplots(figsize=(8, 7))
        for model_id, report in reports.items():
            x, y = zip(*report["curves"][kind])
            area = report["subsets"]["official"]["roc_auc" if kind == "roc" else "average_precision"]
            ax.plot(x, y, label=f"{SHORT[model_id]} ({'AUC' if kind == 'roc' else 'AP'}={area:.4f})", lw=1.2)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel=labels[0], ylabel=labels[1], title=f"Combined {kind.upper()} curves (official test)")
        ax.legend(fontsize=8, loc="lower right" if kind == "roc" else "lower left")
        save(fig, out / f"{kind}_curves.png")
    for model_id, report in reports.items():
        m = report["subsets"]["official"]
        matrix = np.array([[m["true_negatives"], m["false_positives"]],
                           [m["false_negatives"], m["true_positives"]]])
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        ax.imshow(matrix / matrix.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(matrix):
            share = v / matrix[i].sum()
            ax.text(j, i, f"{v:,}\n{share:.1%}", ha="center", va="center",
                    color="white" if share > 0.5 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["benign", "malicious"],
               yticklabels=["benign", "malicious"], xlabel="Predicted", ylabel="Actual",
               title=f"{SHORT[model_id]} confusion matrix")
        save(fig, plots / "confusion_matrices" / f"{model_id}.png")
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
        ax.plot([b["mean_predicted"] for b in report["reliability"]],
                [b["observed_rate"] for b in report["reliability"]], "o-", label="test")
        ax.set(xlabel="Mean predicted probability", ylabel="Observed malicious rate",
               title=f"{SHORT[model_id]} reliability (ECE={m['expected_calibration_error']:.4f})")
        ax.legend()
        save(fig, plots / "reliability" / f"{model_id}.png")

    for model_id in ALL_MODELS:
        meta_path = paths.metadata(model_id)
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if "history" in meta:
            history = meta["history"]
            epochs = [h["epoch"] for h in history]
            for key, title in (("accuracy", "accuracy"), ("loss", "loss")):
                fig, ax = plt.subplots(figsize=(6.5, 4))
                ax.plot(epochs, [h[key] for h in history], "o-", label="training")
                ax.plot(epochs, [h[f"val_{key}"] for h in history], "o-", label="validation")
                ax.axvline(meta["best_epoch"], color="grey", ls=":", label="selected epoch")
                ax.set(xlabel="Epoch", ylabel=title, title=f"{meta['display_name']}: {title} per epoch")
                ax.legend()
                save(fig, plots / "training" / f"{model_id}_{key}.png")
            layer_diagram(meta, plots / "architecture" / f"{model_id}.png")
    ablation = [r for r in comparison["ablation"] if r["status"] == "evaluated"]
    if ablation:
        keys = ["macro_f1", "recall", "precision", "average_precision", "domain_controlled_macro_f1"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        width = 0.8 / len(ablation)
        for i, r in enumerate(ablation):
            ax.bar(np.arange(len(keys)) + i * width, [r[k] for k in keys], width, label=SHORT[r["model_id"]])
        ax.set_xticks(np.arange(len(keys)) + width * (len(ablation) - 1) / 2, keys)
        low = min(r[k] for r in ablation for k in keys)
        ax.set(title="Ablation: CNN vs BiLSTM vs CNN+BiLSTM (test, truncated axis)", ylim=(max(0, low - 0.05), 1.0))
        ax.legend()
        save(fig, out / "ablation.png")
    if tsne:
        embeddings_tsne(profile, "cnn_bilstm", plots / "embeddings" / "cnn_bilstm_tsne.png")
    print("plots written to", plots)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    ap.add_argument("--no-tsne", action="store_true")
    args = ap.parse_args()
    generate(args.profile, not args.no_tsne)
