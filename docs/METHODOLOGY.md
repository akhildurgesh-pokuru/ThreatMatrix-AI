# Methodology

```mermaid
flowchart TD
  A[Raw CSV files] --> B[Parquet conversion] --> C[Audit]
  B --> D[Canonicalise URL + registrable domain]
  D --> E[Training file: remove duplicates and conflicting URLs]
  E --> F[Domain-grouped split: train / validation / calibration]
  F --> G1[Pipeline A: lexical features + TLD indicators]
  F --> G2[Pipeline B: character ids]
  G1 --> H[Six numerical models]
  G2 --> I[CNN, BiLSTM, CNN+BiLSTM]
  G1 --> J[Dual-input hybrid]
  G2 --> J
  H & I & J --> K[Calibration + threshold, frozen]
  K --> L[Held-out test evaluation]
  K --> M[Registry -> inference engine -> FastAPI -> React]
```

## 1. Data handling
* CSV files are streamed to Parquet; the raw files are never modified.
* `canonicalize` removes the scheme, a leading `www.`, leading dots, a default port and a lone trailing slash, strips
  control characters and lower-cases the host. Path and query case and all special characters are preserved. The same
  function is applied to dataset rows and user input.
* The registrable domain comes from the public-suffix snapshot bundled with `tldextract` (private suffixes included,
  so each `*.weebly.com` site is its own group). No network access.

## 2. Splitting and leakage prevention
* Training file only: exact canonical duplicates are collapsed; URLs with both labels are removed.
* `md5(domain:seed) mod 10000` assigns 80 % of the domain space to training, 10 % to validation and 10 % to
  calibration. A domain can therefore never be in two partitions.
* Each profile takes a deterministic class-proportional sample (ordered by a URL hash, so smaller profiles are subsets).
  All models of a profile use the same rows. Manifests with row-id hashes are saved in `data/splits/`.
* Imputation medians, the TLD vocabulary, scalers and the character vocabulary are fitted on training rows only.
* The test file keeps every row. Overlap is flagged, giving three reported subsets.

| Partition | Used for |
|---|---|
| train | fitting models and preprocessing |
| validation | hyperparameter choice, early stopping, calibrator choice, threshold, ensemble, default model |
| calibration | fitting calibrators |
| test file | final reporting only |

## 3. Profiles
| Profile | Training rows | Purpose |
|---|---|---|
| smoke | 10,000 | check that the pipeline runs |
| development | 200,000 | the reported experiment (8 GB laptop, CPU) |
| full | all eligible rows | needs a large-memory machine; not executed here |

## 4. Class imbalance
Balanced class weights computed from the training partition (`scale_pos_weight` for XGBoost). No oversampling, no SMOTE.

## 5. Model selection
Classical models try a few candidates and keep the best validation average precision (the random forest searches on a
60,000-row sub-sample and refits on all training rows). Boosting uses early stopping on the validation partition.
Neural networks keep the epoch with the best validation PR-AUC, with early stopping and learning-rate reduction.
The hybrid additionally runs five short architecture trials.

## 6. Calibration and thresholds
For each model: fit none / sigmoid / isotonic / temperature on the calibration partition and keep the lowest validation
Brier score. The threshold is the highest-recall value within 0.002 of the best macro F1, among thresholds with
validation false-positive rate at most 2 % (if none qualifies the cap is dropped, and this is recorded).

Risk bands shown to users are `likely safe < min(0.30, t) <= suspicious < max(0.70, t) <= likely malicious`, so a
band never contradicts the binary decision. "Suspicious" is a display band, not a trained class. The observed
malicious rate per band on validation data is stored with each model.

## 7. Evaluation
Metrics treat malicious as the positive class. PR-AUC is the trapezoidal area; average precision is also reported.
Single-URL latency covers feature extraction or tokenisation, inference and calibration after a warm-up call; model
load time is measured separately.

## 8. Ensemble
Soft, weighted-soft and hard voting over the best 2-5 models are compared on validation data. The ensemble becomes the
default only if it improves validation macro F1 by at least 0.001. The hybrid remains the primary research model.

## 9. Explainability
| Models | Local | Global |
|---|---|---|
| Logistic Regression, SVM | coefficient × standardised value | coefficients, permutation |
| Random Forest, XGBoost, HistGradientBoosting | TreeSHAP | mean absolute SHAP, built-in, permutation |
| MLP | integrated gradients | permutation |
| CNN, BiLSTM, hybrid | character and segment occlusion | not defined for characters |
| Dual input | occlusion + integrated gradients + branch ablation | permutation on numerical branch |

Rule-based warning indicators are shown separately and labelled as heuristics.

## 10. Adaptation and retraining
`training/retrain.py` validates new labelled data, reports PSI drift, trains candidates in a separate profile, compares
them on unchanged validation rows, promotes only on improvement, snapshots every previous state and can roll back.
Promotion requires unchanged preprocessing; otherwise all models must be retrained together.
