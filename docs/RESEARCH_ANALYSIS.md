# Research analysis

**Paper:** *Detection of Malicious URLs Using a Hybrid Data-driven Adaptable Framework*, 2026 2nd International
Conference on Advances in Intelligent Computing and Applications (AICAPS). DOI 10.1109/AICAPS68631.2026.11452850.
A local copy is in `research/` (not committed to Git: it is licensed through IEEE Xplore).

This project is a **research-inspired implementation and experimental adaptation** of that framework. It is not a
replication.

## 1. Problem statement
Malicious URLs are an entry point for phishing, malware and fraud. Rule and blacklist methods generalise poorly to new
or obfuscated URLs, and many learned detectors act as black boxes.

## 2. Objectives stated in the paper
1. Analyse and classify URLs from a large dataset to detect malicious activity.
2. Extract lexical, structural and statistical URL features.
3. Compare machine-learning and deep-learning models, with CNN + BiLSTM as the proposed hybrid.
4. Explain predictions (feature importance, SHAP).
5. Support real-time detection with a dashboard.

## 3. Proposed methodology
Load URLs → clean and normalise → extract features → train several models → evaluate → ensemble results → deploy and
display on a dashboard (Fig. 1). Missing values: rows with many nulls removed; some numeric columns mean-imputed.
Hybrid model: convolution extracts local character patterns, the feature maps feed a bidirectional LSTM, then fully
connected layers; binary cross-entropy, joint back-propagation.

## 4. Models mentioned
| Where in the paper | Models |
|---|---|
| Abstract and methodology | SVM, Random Forest, Logistic Regression, CNN, BiLSTM, CNN + BiLSTM |
| Model descriptions | XGBoost (prepared with PySpark), Random Forest, CNN + BiLSTM |
| Results and figures | Neural network, XGBoost, Gradient Boosting, MLP, BiLSTM, SVM, Random Forest |

## 5. Explainability in the paper
Gini importance for Random Forest, XGBoost importance scores, a SHAP summary plot, a heatmap labelled "BiLSTM
attention" and a t-SNE plot.

## 6. What the paper does not specify
Layer sizes, filter counts, kernel size, embedding dimension, sequence length, optimiser, learning rate, batch size,
split ratios, random seed and decision threshold are not given. **Every such value in this project is our own design
decision** (Fig. 6 shows a loss curve over 20 epochs, which is the only training-length indication).

## 7. Reported performance values and their inconsistencies
| Location | Model | Train | Test / accuracy | Other |
|---|---|---|---|---|
| Abstract | CNN + BiLSTM | ≈0.983 | 0.986 | |
| Section IV text (before Table 3) | CNN + BiLSTM | 0.9612 | 0.9578 | |
| Text after Table 3 | CNN + BiLSTM | 0.977 | 0.921 | |
| Table 3 | CNN + BiLSTM | | 0.921 | macro P 0.927, R 0.922, F1 0.975 |
| Table 3 | Logistic Regression | | 0.810 | P 0.911, R 0.929, F1 0.917 |
| Table 3 | Random Forest | | 0.830 | P 0.975, R 0.970, F1 0.973 |
| Table 3 | SVM | | 0.882 | P 0.977, R 0.970, F1 0.973 |
| Text with Table 2 | XGBoost | 0.720 | 0.7294 | |
| Section IV comparison | XGBoost | 0.9567 | 0.9534 | |
| Text with Table 1 | Neural network | 0.850 | 0.8490 | |

Points that a reviewer or examiner may raise:

1. Three different CNN + BiLSTM test accuracies (0.986, 0.9578, 0.921) and two for XGBoost (0.7294, 0.9534).
2. Table 3's CNN + BiLSTM macro F1 (0.975) exceeds what its macro precision and recall allow (at most about 0.925,
   because each class's F1 cannot exceed the mean of its precision and recall).
3. Tables 1 and 2 use four "severity" classes with identical recall and support values. From those values the accuracy
   would be about 0.96, not the 0.849 or 0.729 stated.
4. The XGBoost description refers to *accident severity* and causes of accidents, which suggests text carried over from
   a different study.
5. Fig. 5 shows AUC = 1.00 for every listed model while Fig. 10 and the tables disagree on the ranking.
6. Fig. 4 is called an attention heatmap, but no attention mechanism is described.
7. Several in-text citations do not match the reference list (for example, [8] is described as a CNN study but the
   reference is an XGBoost paper, and [10] is described as attention-BiLSTM but the reference is a GRU paper).

We recommend that the authors correct these in any extended version. **None of these figures is reproduced or claimed
by this implementation.**

## 8. Limitations stated in the paper
Class imbalance towards benign URLs; missing metadata (referrer, user agent, domain age); uncertain transfer across
regions, languages and time.

## 9. Dataset comparison
| | Paper | This project |
|---|---|---|
| Dataset | ISCX-URL2016 (UNB CIC) | Kaggle "tabular dataset ready for malicious URL detection" |
| Size | "thousands of entries" | about 6.7 M training and 1.7 M test rows (see the audit) |
| Classes | benign, phishing, spam, malware (and "severity" tables) | binary: benign / malicious |
| Features | dataset's lexical features | recomputed from the raw URL by this project |
| Raw URLs | not discussed | present, so character models are possible |

Because the data, classes and protocol differ, results are **not directly comparable**.

## 10. Improvements introduced here
* Domain-disjoint train / validation / calibration split; the test file is never used for fitting or tuning.
* Test results also reported for unseen URLs and unseen domains, per source and per URL shape.
* One feature extractor shared by training and serving; canonicalisation that removes collection artefacts.
* Probability calibration and a documented threshold rule.
* Occlusion and integrated gradients for neural models instead of an unsupported attention heatmap.
* Ten independently trained models, a validated ensemble check, a model registry with checksums, API, web
  application, retraining with rollback and tests.
* Dual-input hybrid as an explicit project extension.

## 11. Traceability
| Paper component | Implementation |
|---|---|
| Data acquisition and loading | `preprocessing/data_loader.py` |
| Cleaning and missing values | `preprocessing/data_cleaner.py`, `preprocessing/preprocessing_pipeline.py` |
| Dataset analysis, missing-value and correlation plots | `preprocessing/data_audit.py` |
| URL normalisation | `preprocessing/url_parser.py` |
| Lexical / structural / statistical features | `preprocessing/feature_extractor.py`, `feature_schema.py` |
| Character sequences | `preprocessing/url_tokenizer.py` |
| Logistic Regression, RF, SVM, XGBoost, Gradient Boosting, MLP | `models/<name>/` |
| CNN, BiLSTM | `models/cnn/`, `models/bilstm/` |
| CNN + BiLSTM | `models/cnn_bilstm/` |
| Retraining loop (Fig. 1) | `training/retrain.py`, `training/drift.py` |
| Ensemble results (Fig. 1) | `inference/ensemble.py` |
| Metrics, confusion matrices, ROC / PR, t-SNE | `evaluation/` |
| Feature importance and SHAP | `explainability/` |
| Dashboard | `frontend/`, `backend/` |
