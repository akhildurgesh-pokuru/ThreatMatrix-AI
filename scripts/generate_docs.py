"""Generate the documents whose content comes from code and saved results.

    python -m scripts.generate_docs --profile development

Writes FEATURE_DICTIONARY.md always, and MODEL_ARCHITECTURES.md and RESULTS_AND_DISCUSSION.md from the
artifacts of the profile. No number in these files is typed by hand.
"""
from __future__ import annotations

import argparse
import json

from preprocessing.data_loader import ROOT, load_config
from preprocessing.feature_extractor import extract_features
from preprocessing.feature_schema import FEATURES, SUSPICIOUS_KEYWORDS, schema_version
from preprocessing.url_parser import validate_user_url
from training.training_utils import ALL_MODELS, ARTIFACT_NAMES, DISPLAY_NAMES, input_kind, profile_paths

DOCS = ROOT / "docs"
EXAMPLE = "https://www.secure-login.example.com:8080/account/verify.php?user=a1&id=%32#top"

TRAITS = {
    "logistic_regression": ("Linear weights on standardised features",
                            "Fast, small, additive explanations", "Cannot model feature interactions"),
    "random_forest": ("Bagged decision trees", "Captures interactions, little tuning",
                      "Large artifact, slower single-row prediction"),
    "svm": ("Maximum-margin linear classifier", "Fast, robust in high dimensions",
            "Linear; needs calibration for probabilities"),
    "xgboost": ("Regularised gradient-boosted trees", "Strong on tabular data, fast, exact TreeSHAP",
                "Depends on hand-designed features"),
    "gradient_boosting": ("Histogram-based gradient boosting", "Scales well, early stopping",
                          "Depends on hand-designed features"),
    "mlp": ("Dense network", "Smooth non-linear interactions", "Needs scaling; harder to explain"),
    "cnn": ("Convolutions over characters", "Learns local patterns, quick to train",
            "Limited long-range context"),
    "bilstm": ("Recurrent network in both directions", "Models order across the URL",
               "Slow to train and to run"),
    "cnn_bilstm": ("Convolution then bidirectional LSTM", "Local patterns plus sequence context",
                   "Slow; black box without occlusion"),
    "dual_input_hybrid": ("Character branch plus numerical branch", "Combines both views",
                          "Most complex pipeline to maintain"),
}


def table(header, rows) -> str:
    def cell(v):
        if v is None:
            return "—"
        return str(v).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows])


def f4(v):
    return None if v is None else f"{v:.4f}"


def pc(v):
    return None if v is None else f"{100 * v:.2f} %"


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def feature_dictionary() -> None:
    canonical = validate_user_url(EXAMPLE).canonical
    values = extract_features(canonical, already_canonical=True)
    rows = [[f"`{f.name}`", f.group, f.dtype, f.description, f"`{f.definition}`", f"{values[f.name]:.4g}",
             "training median if non-finite", "yes", "yes"] for f in FEATURES]
    top = load_config("training")["numeric"]["top_tlds"]
    text = f"""# Feature dictionary

*Generated from `preprocessing/feature_schema.py` (schema `{schema_version()}`).*

{len(FEATURES)} lexical features, computed from the **canonical** URL. Example input `{EXAMPLE}` is analysed as
`{canonical}`.

* Entropy: `H(s) = -Σ p(c) · log2 p(c)` over the characters of `s`; 0 for an empty string.
* Missing values cannot normally occur (an absent part has length or count 0). Any non-finite value is replaced by the
  training-partition median.
* In addition, one indicator per frequent training TLD (up to {top}) plus `tld=other` is appended; the vocabulary is
  fitted on training rows only and saved with the preprocessor.
* HTTPS is **not** a feature: the dataset contains no scheme.
* Suspicious keywords: {', '.join(SUSPICIOUS_KEYWORDS)}.

{table(['feature', 'group', 'type', 'description', 'definition', 'example', 'missing values', 'used in training',
        'available at inference'], rows)}
"""
    (DOCS / "FEATURE_DICTIONARY.md").write_text(text, encoding="utf-8")


def architectures(profile: str) -> None:
    paths = profile_paths(profile)
    parts = ["# Model architectures", "",
             f"*Generated from the `{profile}` training metadata. Layer sizes and hyperparameters are this project's "
             "decisions; the paper does not specify them.*", ""]
    for number, model_id in enumerate(ALL_MODELS, start=1):
        meta = read(paths.metadata(model_id))
        kind = input_kind(model_id)
        flow = {"numeric": ["Raw URL", "Canonical form", "Lexical features", "Preprocessor", DISPLAY_NAMES[model_id],
                            "Calibration", "Prediction"],
                "char": ["Raw URL", "Canonical form", "Character ids", "Padding/truncation",
                         DISPLAY_NAMES[model_id], "Calibration", "Prediction"],
                "dual": ["Raw URL", "Characters + features", "Two branches", "Fusion", "Calibration", "Prediction"]}
        nodes = " --> ".join(f"N{i}[{label.replace('(', '').replace(')', '')}]" for i, label in enumerate(flow[kind]))
        idea, strength, weakness = TRAITS[model_id]
        parts += [f"## {number}. {DISPLAY_NAMES[model_id]}" + (" (project extension)" if kind == "dual" else
                  " — primary research model" if model_id == "cnn_bilstm" else ""), "",
                  f"{idea}. Strength: {strength.lower()}. Limitation: {weakness.lower()}.", "",
                  "```mermaid", "flowchart LR", "  " + nodes, "```", ""]
        if meta is None:
            parts += ["*Not trained in this profile.*", ""]
            continue
        hyper = {k: v for k, v in meta["hyperparameters"].items() if k not in ("candidates", "experiments")}
        parts += [f"* Implementation: {meta['implementation']}",
                  f"* Input: {'%d numerical columns' % meta['n_features'] if kind != 'char' else 'character ids'}"
                  + (f", sequence length {hyper.get('max_len')}, vocabulary {hyper.get('vocab_size')}"
                     if kind != "numeric" else ""),
                  "* Output: malicious score" + (" (margin, calibrated to a probability)" if model_id == "svm"
                                                 else " (probability, then calibrated)"),
                  f"* Artifact: `{ARTIFACT_NAMES[model_id]}` ({meta['artifact_bytes'] / 1e6:.2f} MB)",
                  f"* Training: {meta['sample_counts']['train']:,} rows in {meta['training_seconds']:.1f} s",
                  f"* Selected hyperparameters: `{json.dumps(hyper)}`"]
        if meta.get("parameters"):
            parts += [f"* Trainable and non-trainable parameters: {meta['parameters']:,}",
                      f"* Best epoch {meta['best_epoch']} of {meta['epochs_run']} (selected by validation PR-AUC)", "",
                      table(["layer", "type", "output shape", "parameters"],
                            [[x["name"], x["type"], x["output_shape"], f"{x['parameters']:,}"] for x in meta["layers"]])]
        if meta.get("best_iteration") is not None:
            parts += [f"* Best boosting iteration: {meta['best_iteration']}"]
        if meta.get("convergence"):
            parts += [f"* Convergence: {meta['convergence']['iterations']} iterations, "
                      f"converged: {meta['convergence']['converged']}"]
        if meta.get("search"):
            parts += ["", "Hyperparameter search (validation average precision):", "",
                      table(["parameters", "AP", "fit rows", "seconds"],
                            [[f"`{json.dumps(r['params'])}`", f4(r["validation_average_precision"]),
                              r["fit_samples"], r["seconds"]] for r in meta["search"]])]
        if meta.get("experiments"):
            parts += ["", "Short architecture trials (validation PR-AUC):", "",
                      table(["change from baseline", "PR-AUC", "parameters", "rows", "epochs"],
                            [[f"`{json.dumps(r['variant'])}`", f4(r["validation_pr_auc"]), f"{r['parameters']:,}",
                              r["fit_samples"], r["epochs"]] for r in meta["experiments"]])]
        parts.append("")
    (DOCS / "MODEL_ARCHITECTURES.md").write_text("\n".join(parts), encoding="utf-8")


def results(profile: str) -> None:
    paths = profile_paths(profile)
    comparison = read(paths.evaluation / "metrics" / "model_comparison.json")
    if not comparison or not comparison.get("default_model"):
        print("no comparison or default model yet; RESULTS_AND_DISCUSSION.md not written")
        return
    rows = [r for r in comparison["rows"] if r["status"] == "evaluated"]
    reports = {r["model_id"]: read(paths.evaluation / "metrics" / f"{r['model_id']}.json") for r in rows}
    calib = {m: read(paths.models / f"{m}.calibration.json") for m in ALL_MODELS}
    manifest = read(ROOT / "data" / "splits" / profile / "manifest.json")
    production = read(paths.models / "production.json")
    ensemble = read(paths.models / "ensemble.json")
    singles = [r for r in rows if r["model_id"] != "ensemble"]
    name = lambda m: DISPLAY_NAMES.get(m, "Soft-voting ensemble")
    best = lambda key, pool=singles, fn=max: fn(pool, key=lambda r: r[key])
    first = reports[singles[0]["model_id"]]
    official = first["subsets"]["official"]
    hw = first["performance"]["hardware"]
    majority = official["benign_samples"] / official["samples"]
    val_rank = sorted((r for r in singles), key=lambda r: -calib[r["model_id"]]["validation_metrics"]["macro_f1"])

    parts = [f"# Results and discussion ({profile} profile)", "",
             "*Generated by `python -m scripts.generate_docs` from the saved evaluation files.*", ""]
    if profile != "full":
        parts += [f"> These models were trained on a **{manifest['partitions']['train']['rows']:,}-row sample**, "
                  "not on the full training file.", ""]
    parts += ["## 1. Experimental method",
              "Domain-disjoint training, validation and calibration partitions; identical rows for all models; "
              "calibration and threshold frozen on validation data; the test file used only for reporting "
              "(see METHODOLOGY.md).", "",
              table(["partition", "rows", "benign", "malicious"],
                    [[k, f"{v['rows']:,}", f"{v['benign']:,}", f"{v['malicious']:,}"]
                     for k, v in manifest["partitions"].items()]), "",
              "## 2. Hardware and software",
              f"{hw.get('cpu', hw['machine'])}, {hw.get('memory_gb', '?')} GB RAM, {hw['system']} {hw['machine']}, "
              f"Python {hw['python']}, CPU only; power source during evaluation: {hw.get('power_source', 'unknown')}. "
              "Package versions: `docs/requirements.lock.txt`.", "",
              "## 3. Test data",
              f"{official['samples']:,} rows, {official['malicious_samples']:,} malicious "
              f"({pc(official['malicious_samples'] / official['samples'])}). Unseen-URL subset: "
              f"{first['subsets']['url_overlap_controlled']['samples']:,} rows. Unseen-domain subset: "
              f"{first['subsets']['domain_overlap_controlled']['samples']:,} rows "
              f"({first['subsets']['domain_overlap_controlled']['malicious_samples']:,} malicious).", "",
              "## 4. Performance on the official test file",
              table(["model", "train acc", "val acc", "test acc", "precision", "recall", "F1", "macro F1",
                     "ROC-AUC", "avg precision", "PR-AUC", "FPR", "FNR"],
                    [[r["model"], f4(r["train_accuracy"]), f4(r["validation_accuracy"]), f4(r["test_accuracy"]),
                      f4(r["precision"]), f4(r["recall"]), f4(r["f1"]), f4(r["macro_f1"]), f4(r["roc_auc"]),
                      f4(r["average_precision"]), f4(r["pr_auc"]), f4(r["false_positive_rate"]),
                      f4(r["false_negative_rate"])] for r in rows]), "",
              "Further per-class, weighted and balanced metrics and confusion counts are in "
              "`evaluation/metrics/model_comparison.csv` and the per-model JSON files.", "",
              table(["model", "true negatives", "false positives", "false negatives", "true positives",
                     "benign precision", "benign F1", "weighted F1", "balanced accuracy"],
                    [[r["model"], *(f"{reports[r['model_id']]['subsets']['official'][k]:,}" for k in
                      ("true_negatives", "false_positives", "false_negatives", "true_positives")),
                      f4(reports[r["model_id"]]["subsets"]["official"]["benign_precision"]),
                      f4(reports[r["model_id"]]["subsets"]["official"]["benign_f1"]),
                      f4(r["weighted_f1"]), f4(r["balanced_accuracy"])] for r in rows]), "",
              "## 5. Model selection and best observed results",
              f"* Default model (chosen on **validation** data): **{name(production['model_id'])}** — "
              f"{production['reason']}.",
              f"* Validation ranking by macro F1: " + ", ".join(
                  f"{r['model']} ({calib[r['model_id']]['validation_metrics']['macro_f1']:.4f})" for r in val_rank) + ".",
              f"* Highest observed test macro F1: **{best('macro_f1')['model']}** ({best('macro_f1')['macro_f1']:.4f}).",
              f"* Highest test recall: **{best('recall')['model']}** ({best('recall')['recall']:.4f}); lowest "
              f"false-positive rate: **{best('false_positive_rate', fn=min)['model']}** "
              f"({best('false_positive_rate', fn=min)['false_positive_rate']:.4f}).",
              f"* Highest unseen-domain macro F1: **{best('domain_controlled_macro_f1')['model']}** "
              f"({best('domain_controlled_macro_f1')['domain_controlled_macro_f1']:.4f}).", ""]
    if ensemble:
        parts += [f"* Ensemble of {', '.join(name(m) for m in ensemble['weights'])} ({ensemble['type']}): validation "
                  f"macro F1 {ensemble['validation_metrics']['macro_f1']:.4f}, change over the best single model "
                  f"{ensemble['gain_over_best_single']:+.4f}; used in production: "
                  f"{'yes' if ensemble['used_in_production'] else 'no'}.", ""]
    ablation = [r for r in singles if r["model_id"] in ("cnn", "bilstm", "cnn_bilstm")]
    if len(ablation) == 3:
        by = {r["model_id"]: r for r in ablation}
        hybrid = by["cnn_bilstm"]
        parts += ["## 6. Ablation: does combining CNN and BiLSTM help?",
                  table(["model", "macro F1", "recall", "precision", "avg precision", "unseen-domain macro F1",
                         "median latency (ms)", "training (s)"],
                        [[r["model"], f4(r["macro_f1"]), f4(r["recall"]), f4(r["precision"]),
                          f4(r["average_precision"]), f4(r["domain_controlled_macro_f1"]),
                          f"{r['median_latency_ms']:.2f}", f"{r['training_seconds']:.0f}"] for r in ablation]), ""]
        for other in ("cnn", "bilstm"):
            o = by[other]
            parts.append(f"* Hybrid minus {o['model']}: macro F1 {hybrid['macro_f1'] - o['macro_f1']:+.4f}, unseen "
                         f"domains {hybrid['domain_controlled_macro_f1'] - o['domain_controlled_macro_f1']:+.4f}, "
                         f"average precision {hybrid['average_precision'] - o['average_precision']:+.4f}.")
        parts += ["", "Single run with one seed: differences of a few thousandths should not be treated as "
                  "established.", ""]
    parts += ["## 7. Overfitting and underfitting",
              table(["model", "train macro F1", "validation macro F1", "test macro F1", "train − validation"],
                    [[r["model"], f4(calib[r["model_id"]]["train_metrics"]["macro_f1"]),
                      f4(calib[r["model_id"]]["validation_metrics"]["macro_f1"]), f4(r["macro_f1"]),
                      f4(calib[r["model_id"]]["train_metrics"]["macro_f1"]
                         - calib[r["model_id"]]["validation_metrics"]["macro_f1"])] for r in singles]), "",
              "A large train − validation gap indicates memorisation of training domains and patterns. Low values on "
              "all three columns indicate underfitting (typically the linear models). Test scores can exceed "
              "validation scores because the test file shares domains with the training file while validation does "
              "not.", "",
              "## 8. Generalisation to unseen URLs and domains",
              table(["model", "official macro F1", "unseen URLs", "unseen domains", "unseen-domain recall",
                     "unseen-domain FPR"],
                    [[r["model"], f4(r["macro_f1"]), f4(r["url_controlled_macro_f1"]),
                      f4(r["domain_controlled_macro_f1"]), f4(r["domain_controlled_recall"]),
                      f4(r["domain_controlled_false_positive_rate"])] for r in rows]), "",
              "## 9. Source and URL-shape effects"]
    pick = production["model_id"] if production["model_id"] in reports else best("macro_f1")["model_id"]
    shape = reports[pick]["by_url_shape"]
    parts += [f"For {name(pick)}:", "",
              table(["URL shape", "rows", "malicious share", "recall", "FPR", "macro F1"],
                    [[k.replace("_", " "), f"{v['samples']:,}", pc(v["malicious_samples"] / v["samples"]),
                      f4(v["recall"]), f4(v["false_positive_rate"]), f4(v["macro_f1"])] for k, v in shape.items()]), "",
              table(["source", "rows", "malicious", "accuracy", "FPR", "FNR"],
                    [[s["source"], f"{s['samples']:,}", f"{s['malicious_samples']:,}", f4(s["accuracy"]),
                      f4(s["false_positive_rate"]), f4(s["false_negative_rate"])]
                     for s in reports[pick]["by_source"]]), "",
              "## 10. Class imbalance and why accuracy is not enough",
              f"Predicting *benign* for every test row would score {pc(majority)} accuracy while detecting no malicious "
              "URL. Recall, false-negative rate, precision, macro F1 and precision-recall curves expose this. Class "
              "weights raise recall at the cost of some precision; the threshold then limits false positives.", "",
              "## 11. Calibration",
              table(["model", "method", "threshold", "validation Brier", "test Brier", "test ECE"],
                    [[r["model"], calib[r["model_id"]]["calibrator"]["method"], f"{r['threshold']:.3f}",
                      f4(calib[r["model_id"]]["validation_metrics"]["brier_score"]),
                      f4(reports[r["model_id"]]["subsets"]["official"]["brier_score"]),
                      f4(reports[r["model_id"]]["subsets"]["official"]["expected_calibration_error"])]
                     for r in singles]), "",
              "## 12. Computational cost",
              table(["model", "training (s)", "artifact (MB)", "load (s)", "median latency (ms)", "p95 (ms)",
                     "batch URLs/s (model only)"],
                    [[r["model"], f"{r['training_seconds']:.1f}", f"{r['artifact_mb']:.2f}",
                      f"{reports[r['model_id']]['performance']['cold_load_seconds']:.3f}",
                      f"{r['median_latency_ms']:.2f}", f"{r['p95_latency_ms']:.2f}",
                      f"{r['urls_per_second']:,.0f}"] for r in singles]), "",
              f"Shared preprocessing ran at "
              f"{first['performance']['shared_preprocessing_urls_per_second']:,.0f} URLs per second.", "",
              "## 13. Advantages and limitations",
              table(["model", "idea", "advantage", "limitation"],
                    [[DISPLAY_NAMES[m], *TRAITS[m]] for m in ALL_MODELS]), "",
              "## 14. Comparison with the original paper",
              "The paper reports several different CNN + BiLSTM test accuracies (0.986, 0.9578 and 0.921) on "
              "ISCX-URL2016. This project uses another dataset, binary labels and a different protocol, so **no "
              "superiority or inferiority is claimed**. See RESEARCH_ANALYSIS.md.", ""]
    notes = DOCS / "_results_notes.md"
    if notes.exists():
        parts += [notes.read_text().rstrip(), ""]
    (DOCS / "RESULTS_AND_DISCUSSION.md").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="development", choices=["smoke", "development", "full"])
    args = ap.parse_args()
    DOCS.mkdir(exist_ok=True)
    feature_dictionary()
    architectures(args.profile)
    results(args.profile)
    print("documents written to docs/")
