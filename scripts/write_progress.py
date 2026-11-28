"""Write docs/DEVELOPMENT_PROGRESS.md and the phase statuses in project_status.json.

The phase records below describe the build session of 28 November 2026. Test counts and metrics are not repeated here;
they are generated into FINAL_VERIFICATION_REPORT.md and RESULTS_AND_DISCUSSION.md.
"""
from __future__ import annotations

from preprocessing.data_loader import ROOT
from training.experiment_tracker import set_phase

C, P = "Completed", "Partially completed"

# (number, name, status, files, commands, tests / results, errors and fixes, remaining limitations)
PHASES = [
    (1, "Research paper analysis and planning", C, "docs/RESEARCH_ANALYSIS.md", "read the PDF",
     "traceability table; inconsistent figures documented", "none", "paper omits most hyperparameters"),
    (2, "Environment inspection and initialisation", C, "requirements*.txt, configs/, scripts/setup_environment.py",
     "uv venv; setup_environment --check", "Apple M2, 8 GB, CPU only", "none", "no GPU acceleration used"),
    (3, "Dataset exploration and quality analysis", C, "preprocessing/data_loader.py, data_audit.py",
     "python -m preprocessing.data_audit", "6,728,848 train and 1,682,213 test rows audited",
     "first conversion command hung on a stray shell `cat`; stopped and rewritten. Dead code removed from the audit",
     "strong source bias in the data"),
    (4, "Preprocessing and feature engineering", C,
     "url_parser.py, feature_extractor.py, feature_schema.py, url_tokenizer.py, preprocessing_pipeline.py",
     "python -m preprocessing.prepare", "2 training rows without a hostname dropped", "none",
     "dataset feature columns not reproducible, so not used"),
    (5, "Splits and leakage prevention", C, "data_cleaner.py, split_dataset.py", "python -m preprocessing.prepare",
     "432,920 duplicates and 1,074 conflicting URLs removed; no domain shared between partitions", "none",
     "official test file overlaps the training file (reported separately)"),
    (6, "Logistic Regression", C, "models/logistic_regression/", "train_all (smoke, development)",
     "trained, saved, evaluated", "none", "underfits"),
    (7, "Random Forest", C, "models/random_forest/", "train_all", "trained, saved, evaluated", "none",
     "search used a 60,000-row sub-sample"),
    (8, "Support Vector Machine", C, "models/svm/", "train_all", "linear SVM trained and calibrated", "none",
     "RBF experiment not implemented"),
    (9, "XGBoost", C, "models/xgboost/", "train_all", "trained, saved, evaluated", "none", "CPU histogram method"),
    (10, "Gradient Boosting", C, "models/gradient_boosting/", "train_all", "HistGradientBoosting trained", "none",
     "conventional GradientBoosting comparison not implemented"),
    (11, "Multilayer Perceptron", C, "models/mlp/", "train_all", "trained, saved, evaluated", "none", ""),
    (12, "CNN", C, "models/cnn/", "train_all", "trained, saved, evaluated", "none", "128-character input"),
    (13, "BiLSTM", C, "models/bilstm/", "train_all", "trained, saved, evaluated", "none", "slow on CPU"),
    (14, "Hybrid CNN + BiLSTM", C, "models/cnn_bilstm/, preprocessing/keras_layers.py", "train_all",
     "five architecture trials, then full training; ablation reported",
     "saved model failed to load in a fresh process (custom layer not registered); fixed in model_loader and covered "
     "by a regression test", "limited hyperparameter trials"),
    (15, "Dual-input hybrid (optional)", C, "models/dual_input_hybrid/", "train_all --include-optional",
     "trained, saved, evaluated", "none", "no clear test gain over the hybrid"),
    (16, "Calibration and threshold selection", C, "training/calibration.py, threshold_selection.py, finalize.py",
     "python -m training.finalize", "frozen before test evaluation", "none",
     "calibration holds only for similar data"),
    (17, "Held-out test evaluation", C, "evaluation/evaluate_all.py", "python -m evaluation.evaluate_all",
     "all models on the same test rows, three subsets", "none (rehearsed on validation rows first)", ""),
    (18, "Model comparison and analysis", C, "evaluation/compare_models.py, visualization.py, scripts/generate_docs.py",
     "visualization; generate_docs", "comparison table, plots, discussion", "none", "single seed"),
    (19, "Explainable AI", C, "explainability/", "python -m explainability.generate_global",
     "local and global explanations", "Keras input-structure warning fixed",
     "no global importance for character-only models"),
    (20, "Model registry and inference", C, "inference/", "models.<name>.predict", "checksums verified before load",
     "ensemble latency included model loading; fixed", ""),
    (21, "FastAPI backend", C, "backend/", "uvicorn backend.main:app", "API tests", "none", "no authentication"),
    (22, "SQLite scan history", C, "backend/database.py, services/history.py", "API tests",
     "opt-in, redacted, CSV export", "none", ""),
    (23, "React frontend", C, "frontend/", "npm run build; npm test", "eight pages",
     "5 dependency advisories removed by upgrading vitest and react-router-dom; missing ResizeObserver in tests",
     ""),
    (24, "Integration", C, "scripts/start.py, start.command", "python -m scripts.start", "checked in a browser",
     "slow first request (added warm-up); Explain button missing for ensemble results (added)", ""),
    (25, "Unit and integration testing", C, "tests/", "verify_project --run-tests",
     "see FINAL_VERIFICATION_REPORT.md",
     "one test assumed reserved domains have a known TLD; corrected. Integration tests inherited the synthetic "
     "artifact folder from other tests; isolated", "retraining workflow not exercised"),
    (26, "Security testing and performance", C, "backend/middleware/, tests/test_security.py", "pytest",
     "no network access, limits, CORS, redaction", "none", "recurrent-model latency not optimised"),
    (27, "Deployment configuration (local)", P, "scripts/start.py, start.command, docs/DEPLOYMENT_GUIDE.md",
     "python -m scripts.start", "local start-up verified",
     "Docker files removed at the project owner's request", "no container deployment; macOS only tested"),
    (28, "Documentation and verification", C, "README.md, docs/", "generate_docs; verify_project",
     "see FINAL_VERIFICATION_REPORT.md", "none", "Colab/Kaggle notebooks not executed"),
]


def main() -> None:
    lines = ["# Development progress", "", __doc__.split("\n\n", 1)[1].strip(), "",
             "| # | Phase | Status |", "|---|---|---|"]
    lines += [f"| {p[0]} | {p[1]} | {p[2]} |" for p in PHASES]
    for number, name, status, files, commands, results, errors, limits in PHASES:
        lines += ["", f"## Phase {number}: {name}", "", f"* Status: {status}", f"* Files created or changed: {files}",
                  f"* Commands: {commands}", f"* Tests and results: {results}", f"* Errors and fixes: {errors}",
                  f"* Remaining limitations: {limits or 'none noted'}"]
        set_phase(number, name, status)
    (ROOT / "docs" / "DEVELOPMENT_PROGRESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("progress written")


if __name__ == "__main__":
    main()
