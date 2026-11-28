# Development progress

The phase records below describe the build session of 28 November 2026. Test counts and metrics are not repeated here;
they are generated into FINAL_VERIFICATION_REPORT.md and RESULTS_AND_DISCUSSION.md.

| # | Phase | Status |
|---|---|---|
| 1 | Research paper analysis and planning | Completed |
| 2 | Environment inspection and initialisation | Completed |
| 3 | Dataset exploration and quality analysis | Completed |
| 4 | Preprocessing and feature engineering | Completed |
| 5 | Splits and leakage prevention | Completed |
| 6 | Logistic Regression | Completed |
| 7 | Random Forest | Completed |
| 8 | Support Vector Machine | Completed |
| 9 | XGBoost | Completed |
| 10 | Gradient Boosting | Completed |
| 11 | Multilayer Perceptron | Completed |
| 12 | CNN | Completed |
| 13 | BiLSTM | Completed |
| 14 | Hybrid CNN + BiLSTM | Completed |
| 15 | Dual-input hybrid (optional) | Completed |
| 16 | Calibration and threshold selection | Completed |
| 17 | Held-out test evaluation | Completed |
| 18 | Model comparison and analysis | Completed |
| 19 | Explainable AI | Completed |
| 20 | Model registry and inference | Completed |
| 21 | FastAPI backend | Completed |
| 22 | SQLite scan history | Completed |
| 23 | React frontend | Completed |
| 24 | Integration | Completed |
| 25 | Unit and integration testing | Completed |
| 26 | Security testing and performance | Completed |
| 27 | Deployment configuration (local) | Partially completed |
| 28 | Documentation and verification | Completed |

## Phase 1: Research paper analysis and planning

* Status: Completed
* Files created or changed: docs/RESEARCH_ANALYSIS.md
* Commands: read the PDF
* Tests and results: traceability table; inconsistent figures documented
* Errors and fixes: none
* Remaining limitations: paper omits most hyperparameters

## Phase 2: Environment inspection and initialisation

* Status: Completed
* Files created or changed: requirements*.txt, configs/, scripts/setup_environment.py
* Commands: uv venv; setup_environment --check
* Tests and results: Apple M2, 8 GB, CPU only
* Errors and fixes: none
* Remaining limitations: no GPU acceleration used

## Phase 3: Dataset exploration and quality analysis

* Status: Completed
* Files created or changed: preprocessing/data_loader.py, data_audit.py
* Commands: python -m preprocessing.data_audit
* Tests and results: 6,728,848 train and 1,682,213 test rows audited
* Errors and fixes: first conversion command hung on a stray shell `cat`; stopped and rewritten. Dead code removed from the audit
* Remaining limitations: strong source bias in the data

## Phase 4: Preprocessing and feature engineering

* Status: Completed
* Files created or changed: url_parser.py, feature_extractor.py, feature_schema.py, url_tokenizer.py, preprocessing_pipeline.py
* Commands: python -m preprocessing.prepare
* Tests and results: 2 training rows without a hostname dropped
* Errors and fixes: none
* Remaining limitations: dataset feature columns not reproducible, so not used

## Phase 5: Splits and leakage prevention

* Status: Completed
* Files created or changed: data_cleaner.py, split_dataset.py
* Commands: python -m preprocessing.prepare
* Tests and results: 432,920 duplicates and 1,074 conflicting URLs removed; no domain shared between partitions
* Errors and fixes: none
* Remaining limitations: official test file overlaps the training file (reported separately)

## Phase 6: Logistic Regression

* Status: Completed
* Files created or changed: models/logistic_regression/
* Commands: train_all (smoke, development)
* Tests and results: trained, saved, evaluated
* Errors and fixes: none
* Remaining limitations: underfits

## Phase 7: Random Forest

* Status: Completed
* Files created or changed: models/random_forest/
* Commands: train_all
* Tests and results: trained, saved, evaluated
* Errors and fixes: none
* Remaining limitations: search used a 60,000-row sub-sample

## Phase 8: Support Vector Machine

* Status: Completed
* Files created or changed: models/svm/
* Commands: train_all
* Tests and results: linear SVM trained and calibrated
* Errors and fixes: none
* Remaining limitations: RBF experiment not implemented

## Phase 9: XGBoost

* Status: Completed
* Files created or changed: models/xgboost/
* Commands: train_all
* Tests and results: trained, saved, evaluated
* Errors and fixes: none
* Remaining limitations: CPU histogram method

## Phase 10: Gradient Boosting

* Status: Completed
* Files created or changed: models/gradient_boosting/
* Commands: train_all
* Tests and results: HistGradientBoosting trained
* Errors and fixes: none
* Remaining limitations: conventional GradientBoosting comparison not implemented

## Phase 11: Multilayer Perceptron

* Status: Completed
* Files created or changed: models/mlp/
* Commands: train_all
* Tests and results: trained, saved, evaluated
* Errors and fixes: none
* Remaining limitations: none noted

## Phase 12: CNN

* Status: Completed
* Files created or changed: models/cnn/
* Commands: train_all
* Tests and results: trained, saved, evaluated
* Errors and fixes: none
* Remaining limitations: 128-character input

## Phase 13: BiLSTM

* Status: Completed
* Files created or changed: models/bilstm/
* Commands: train_all
* Tests and results: trained, saved, evaluated
* Errors and fixes: none
* Remaining limitations: slow on CPU

## Phase 14: Hybrid CNN + BiLSTM

* Status: Completed
* Files created or changed: models/cnn_bilstm/, preprocessing/keras_layers.py
* Commands: train_all
* Tests and results: five architecture trials, then full training; ablation reported
* Errors and fixes: saved model failed to load in a fresh process (custom layer not registered); fixed in model_loader and covered by a regression test
* Remaining limitations: limited hyperparameter trials

## Phase 15: Dual-input hybrid (optional)

* Status: Completed
* Files created or changed: models/dual_input_hybrid/
* Commands: train_all --include-optional
* Tests and results: trained, saved, evaluated
* Errors and fixes: none
* Remaining limitations: no clear test gain over the hybrid

## Phase 16: Calibration and threshold selection

* Status: Completed
* Files created or changed: training/calibration.py, threshold_selection.py, finalize.py
* Commands: python -m training.finalize
* Tests and results: frozen before test evaluation
* Errors and fixes: none
* Remaining limitations: calibration holds only for similar data

## Phase 17: Held-out test evaluation

* Status: Completed
* Files created or changed: evaluation/evaluate_all.py
* Commands: python -m evaluation.evaluate_all
* Tests and results: all models on the same test rows, three subsets
* Errors and fixes: none (rehearsed on validation rows first)
* Remaining limitations: none noted

## Phase 18: Model comparison and analysis

* Status: Completed
* Files created or changed: evaluation/compare_models.py, visualization.py, scripts/generate_docs.py
* Commands: visualization; generate_docs
* Tests and results: comparison table, plots, discussion
* Errors and fixes: none
* Remaining limitations: single seed

## Phase 19: Explainable AI

* Status: Completed
* Files created or changed: explainability/
* Commands: python -m explainability.generate_global
* Tests and results: local and global explanations
* Errors and fixes: Keras input-structure warning fixed
* Remaining limitations: no global importance for character-only models

## Phase 20: Model registry and inference

* Status: Completed
* Files created or changed: inference/
* Commands: models.<name>.predict
* Tests and results: checksums verified before load
* Errors and fixes: ensemble latency included model loading; fixed
* Remaining limitations: none noted

## Phase 21: FastAPI backend

* Status: Completed
* Files created or changed: backend/
* Commands: uvicorn backend.main:app
* Tests and results: API tests
* Errors and fixes: none
* Remaining limitations: no authentication

## Phase 22: SQLite scan history

* Status: Completed
* Files created or changed: backend/database.py, services/history.py
* Commands: API tests
* Tests and results: opt-in, redacted, CSV export
* Errors and fixes: none
* Remaining limitations: none noted

## Phase 23: React frontend

* Status: Completed
* Files created or changed: frontend/
* Commands: npm run build; npm test
* Tests and results: eight pages
* Errors and fixes: 5 dependency advisories removed by upgrading vitest and react-router-dom; missing ResizeObserver in tests
* Remaining limitations: none noted

## Phase 24: Integration

* Status: Completed
* Files created or changed: scripts/start.py, start.command
* Commands: python -m scripts.start
* Tests and results: checked in a browser
* Errors and fixes: slow first request (added warm-up); Explain button missing for ensemble results (added)
* Remaining limitations: none noted

## Phase 25: Unit and integration testing

* Status: Completed
* Files created or changed: tests/
* Commands: verify_project --run-tests
* Tests and results: see FINAL_VERIFICATION_REPORT.md
* Errors and fixes: one test assumed reserved domains have a known TLD; corrected. Integration tests inherited the synthetic artifact folder from other tests; isolated
* Remaining limitations: retraining workflow not exercised

## Phase 26: Security testing and performance

* Status: Completed
* Files created or changed: backend/middleware/, tests/test_security.py
* Commands: pytest
* Tests and results: no network access, limits, CORS, redaction
* Errors and fixes: none
* Remaining limitations: recurrent-model latency not optimised

## Phase 27: Deployment configuration (local)

* Status: Partially completed
* Files created or changed: scripts/start.py, start.command, docs/DEPLOYMENT_GUIDE.md
* Commands: python -m scripts.start
* Tests and results: local start-up verified
* Errors and fixes: Docker files removed at the project owner's request
* Remaining limitations: no container deployment; macOS only tested

## Phase 28: Documentation and verification

* Status: Completed
* Files created or changed: README.md, docs/
* Commands: generate_docs; verify_project
* Tests and results: see FINAL_VERIFICATION_REPORT.md
* Errors and fixes: none
* Remaining limitations: Colab/Kaggle notebooks not executed
