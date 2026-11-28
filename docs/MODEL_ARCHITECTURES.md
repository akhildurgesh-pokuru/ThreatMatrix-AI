# Model architectures

*Generated from the `development` training metadata. Layer sizes and hyperparameters are this project's decisions; the paper does not specify them.*

## 1. Logistic Regression

Linear weights on standardised features. Strength: fast, small, additive explanations. Limitation: cannot model feature interactions.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Lexical features] --> N3[Preprocessor] --> N4[Logistic Regression] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: sklearn.linear_model.LogisticRegression
* Input: 95 numerical columns
* Output: malicious score (probability, then calibrated)
* Artifact: `logistic_regression.joblib` (0.00 MB)
* Training: 200,000 rows in 10.4 s
* Selected hyperparameters: `{"C": 0.1, "solver": "lbfgs", "penalty": "l2", "class_weight": "balanced", "max_iter": 3000}`
* Convergence: 99 iterations, converged: True

Hyperparameter search (validation average precision):

| parameters | AP | fit rows | seconds |
|---|---|---|---|
| `{"C": 1.0}` | 0.8603 | 200000 | 2.6 |
| `{"C": 0.01}` | 0.8594 | 200000 | 1.3 |
| `{"C": 0.1}` | 0.8606 | 200000 | 2.0 |
| `{"C": 10.0}` | 0.8602 | 200000 | 2.6 |

## 2. Random Forest

Bagged decision trees. Strength: captures interactions, little tuning. Limitation: large artifact, slower single-row prediction.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Lexical features] --> N3[Preprocessor] --> N4[Random Forest] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: sklearn.ensemble.RandomForestClassifier
* Input: 95 numerical columns
* Output: malicious score (probability, then calibrated)
* Artifact: `random_forest.joblib` (34.97 MB)
* Training: 200,000 rows in 23.0 s
* Selected hyperparameters: `{"n_estimators": 100, "max_depth": 30, "min_samples_split": 10, "min_samples_leaf": 2, "max_features": 0.3, "criterion": "gini", "class_weight": "balanced"}`

Hyperparameter search (validation average precision):

| parameters | AP | fit rows | seconds |
|---|---|---|---|
| `{"n_estimators": 100, "max_depth": 30, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "criterion": "gini"}` | 0.8818 | 60000 | 1.1 |
| `{"n_estimators": 100, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 3, "max_features": "sqrt", "criterion": "gini"}` | 0.8840 | 60000 | 1.0 |
| `{"n_estimators": 200, "max_depth": 30, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "criterion": "gini"}` | 0.8821 | 60000 | 2.1 |
| `{"n_estimators": 100, "max_depth": 30, "min_samples_split": 10, "min_samples_leaf": 2, "max_features": 0.3, "criterion": "gini"}` | 0.8846 | 60000 | 2.7 |
| `{"n_estimators": 100, "max_depth": 30, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "criterion": "entropy"}` | 0.8828 | 60000 | 1.1 |

## 3. Linear SVM

Maximum-margin linear classifier. Strength: fast, robust in high dimensions. Limitation: linear; needs calibration for probabilities.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Lexical features] --> N3[Preprocessor] --> N4[Linear SVM] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: sklearn.svm.LinearSVC
* Input: 95 numerical columns
* Output: malicious score (margin, calibrated to a probability)
* Artifact: `svm.joblib` (0.00 MB)
* Training: 200,000 rows in 39.0 s
* Selected hyperparameters: `{"C": 0.01, "loss": "squared_hinge", "dual": false, "class_weight": "balanced", "max_iter": 5000}`
* Convergence: 10 iterations, converged: True

Hyperparameter search (validation average precision):

| parameters | AP | fit rows | seconds |
|---|---|---|---|
| `{"C": 1.0}` | 0.8561 | 200000 | 7.4 |
| `{"C": 0.01}` | 0.8567 | 200000 | 6.9 |
| `{"C": 0.1}` | 0.8562 | 200000 | 7.3 |
| `{"C": 10.0}` | 0.8561 | 200000 | 9.3 |

## 4. XGBoost

Regularised gradient-boosted trees. Strength: strong on tabular data, fast, exact treeshap. Limitation: depends on hand-designed features.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Lexical features] --> N3[Preprocessor] --> N4[XGBoost] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: xgboost (native Booster API)
* Input: 95 numerical columns
* Output: malicious score (probability, then calibrated)
* Artifact: `xgboost.json` (3.93 MB)
* Training: 200,000 rows in 24.7 s
* Selected hyperparameters: `{"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist", "device": "cpu", "nthread": 6, "max_depth": 9, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "reg_alpha": 0.1, "reg_lambda": 2.0, "scale_pos_weight": 3.6288795796977342, "seed": 42}`
* Best boosting iteration: 299

Hyperparameter search (validation average precision):

| parameters | AP | fit rows | seconds |
|---|---|---|---|
| `{"max_depth": 9, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1, "reg_alpha": 0.0, "reg_lambda": 1.0}` | 0.9049 | 200000 | 4.0 |
| `{"max_depth": 6, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1, "reg_alpha": 0.0, "reg_lambda": 1.0}` | 0.9047 | 200000 | 4.9 |
| `{"max_depth": 9, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "reg_alpha": 0.1, "reg_lambda": 2.0}` | 0.9052 | 200000 | 5.8 |
| `{"max_depth": 3, "learning_rate": 0.1, "subsample": 1.0, "colsample_bytree": 1.0, "min_child_weight": 1, "reg_alpha": 0.0, "reg_lambda": 1.0}` | 0.8953 | 200000 | 3.9 |

## 5. Gradient Boosting (HistGradientBoosting)

Histogram-based gradient boosting. Strength: scales well, early stopping. Limitation: depends on hand-designed features.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Lexical features] --> N3[Preprocessor] --> N4[Gradient Boosting HistGradientBoosting] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: sklearn.ensemble.HistGradientBoostingClassifier
* Input: 95 numerical columns
* Output: malicious score (probability, then calibrated)
* Artifact: `gradient_boosting.joblib` (2.23 MB)
* Training: 200,000 rows in 135.6 s
* Selected hyperparameters: `{"learning_rate": 0.05, "max_iter": 400, "max_leaf_nodes": 127, "max_depth": 12, "min_samples_leaf": 50, "l2_regularization": 1.0, "class_weight": "balanced"}`
* Best boosting iteration: 400

Hyperparameter search (validation average precision):

| parameters | AP | fit rows | seconds |
|---|---|---|---|
| `{"learning_rate": 0.1, "max_iter": 400, "max_leaf_nodes": 127, "max_depth": null, "min_samples_leaf": 20, "l2_regularization": 1.0}` | 0.9049 | 200000 | 24.3 |
| `{"learning_rate": 0.1, "max_iter": 400, "max_leaf_nodes": 63, "max_depth": null, "min_samples_leaf": 20, "l2_regularization": 0.0}` | 0.9045 | 200000 | 27.5 |
| `{"learning_rate": 0.05, "max_iter": 400, "max_leaf_nodes": 127, "max_depth": 12, "min_samples_leaf": 50, "l2_regularization": 1.0}` | 0.9061 | 200000 | 29.0 |
| `{"learning_rate": 0.1, "max_iter": 400, "max_leaf_nodes": 31, "max_depth": null, "min_samples_leaf": 20, "l2_regularization": 0.0}` | 0.9052 | 200000 | 21.0 |

## 6. Multilayer Perceptron

Dense network. Strength: smooth non-linear interactions. Limitation: needs scaling; harder to explain.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Lexical features] --> N3[Preprocessor] --> N4[Multilayer Perceptron] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: Keras
* Input: 95 numerical columns
* Output: malicious score (probability, then calibrated)
* Artifact: `mlp.keras` (0.32 MB)
* Training: 200,000 rows in 28.1 s
* Selected hyperparameters: `{"learning_rate": 0.001, "dropout": 0.3, "units": [128, 64, 32], "batch_size": 512, "max_epochs": 25, "optimizer": "adam", "loss": "binary_crossentropy"}`
* Trainable and non-trainable parameters: 23,169
* Best epoch 25 of 25 (selected by validation PR-AUC)

| layer | type | output shape | parameters |
|---|---|---|---|
| features | InputLayer | (None, 95) | 0 |
| dense | Dense | (None, 128) | 12,288 |
| batch_normalization | BatchNormalization | (None, 128) | 512 |
| dropout | Dropout | (None, 128) | 0 |
| dense_1 | Dense | (None, 64) | 8,256 |
| dense_2 | Dense | (None, 32) | 2,080 |
| malicious_probability | Dense | (None, 1) | 33 |

## 7. Character CNN

Convolutions over characters. Strength: learns local patterns, quick to train. Limitation: limited long-range context.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Character ids] --> N3[Padding/truncation] --> N4[Character CNN] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: Keras
* Input: character ids, sequence length 128, vocabulary 91
* Output: malicious score (probability, then calibrated)
* Artifact: `cnn.keras` (0.96 MB)
* Training: 200,000 rows in 619.7 s
* Selected hyperparameters: `{"embedding_dim": 64, "filters": [128, 64], "kernel_sizes": [5, 3], "dense_units": 64, "dropout": 0.3, "learning_rate": 0.001, "max_epochs": 30, "optimizer": "adam", "loss": "binary_crossentropy", "max_len": 128, "vocab_size": 91}`
* Trainable and non-trainable parameters: 75,777
* Best epoch 6 of 9 (selected by validation PR-AUC)

| layer | type | output shape | parameters |
|---|---|---|---|
| characters | InputLayer | (None, 128) | 0 |
| char_embedding | Embedding | (None, 128, 64) | 5,824 |
| conv1d | Conv1D | (None, 128, 128) | 41,088 |
| max_pooling1d | MaxPooling1D | (None, 64, 128) | 0 |
| conv1d_1 | Conv1D | (None, 64, 64) | 24,640 |
| global_max_pooling1d | GlobalMaxPooling1D | (None, 64) | 0 |
| representation | Dense | (None, 64) | 4,160 |
| dropout | Dropout | (None, 64) | 0 |
| malicious_probability | Dense | (None, 1) | 65 |

## 8. Character BiLSTM

Recurrent network in both directions. Strength: models order across the url. Limitation: slow to train and to run.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Character ids] --> N3[Padding/truncation] --> N4[Character BiLSTM] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: Keras
* Input: character ids, sequence length 128, vocabulary 91
* Output: malicious score (probability, then calibrated)
* Artifact: `bilstm.keras` (1.01 MB)
* Training: 200,000 rows in 2533.7 s
* Selected hyperparameters: `{"embedding_dim": 64, "lstm_units": 64, "dense_units": 64, "dropout": 0.3, "learning_rate": 0.001, "max_epochs": 30, "optimizer": "adam", "loss": "binary_crossentropy", "max_len": 128, "vocab_size": 91}`
* Trainable and non-trainable parameters: 80,193
* Best epoch 10 of 12 (selected by validation PR-AUC)

| layer | type | output shape | parameters |
|---|---|---|---|
| characters | InputLayer | (None, 128) | 0 |
| char_embedding | Embedding | (None, 128, 64) | 5,824 |
| bidirectional | Bidirectional | (None, 128) | 66,048 |
| representation | Dense | (None, 64) | 8,256 |
| dropout | Dropout | (None, 64) | 0 |
| malicious_probability | Dense | (None, 1) | 65 |

## 9. Hybrid CNN + BiLSTM — primary research model

Convolution then bidirectional LSTM. Strength: local patterns plus sequence context. Limitation: slow; black box without occlusion.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Canonical form] --> N2[Character ids] --> N3[Padding/truncation] --> N4[Hybrid CNN + BiLSTM] --> N5[Calibration] --> N6[Prediction]
```

* Implementation: Keras
* Input: character ids, sequence length 128, vocabulary 91
* Output: malicious score (probability, then calibrated)
* Artifact: `cnn_bilstm.keras` (1.91 MB)
* Training: 200,000 rows in 1761.2 s
* Selected hyperparameters: `{"embedding_dim": 64, "filters": 128, "kernel_size": 5, "lstm_units": 64, "dense_units": 64, "dropout": 0.3, "learning_rate": 0.002, "max_epochs": 30, "optimizer": "adam", "loss": "binary_crossentropy", "max_len": 128, "vocab_size": 91}`
* Trainable and non-trainable parameters: 154,049
* Best epoch 6 of 9 (selected by validation PR-AUC)

| layer | type | output shape | parameters |
|---|---|---|---|
| characters | InputLayer | (None, 128) | 0 |
| char_embedding | Embedding | (None, 128, 64) | 5,824 |
| conv | Conv1D | (None, 128, 128) | 41,088 |
| pool | MaxPooling1D | (None, 64, 128) | 0 |
| padding_mask | PooledPaddingMask | (None, 64) | 0 |
| bilstm | Bidirectional | (None, 128) | 98,816 |
| representation | Dense | (None, 64) | 8,256 |
| dropout_5 | Dropout | (None, 64) | 0 |
| malicious_probability | Dense | (None, 1) | 65 |

Short architecture trials (validation PR-AUC):

| change from baseline | PR-AUC | parameters | rows | epochs |
|---|---|---|---|---|
| `{}` | 0.8850 | 154,049 | 40000 | 3 |
| `{"filters": 64}` | 0.8820 | 100,737 | 40000 | 3 |
| `{"kernel_size": 3}` | 0.8789 | 137,665 | 40000 | 3 |
| `{"embedding_dim": 32}` | 0.8779 | 130,657 | 40000 | 3 |
| `{"learning_rate": 0.002}` | 0.8936 | 154,049 | 40000 | 3 |

## 10. Dual-Input Hybrid (project extension)

Character branch plus numerical branch. Strength: combines both views. Limitation: most complex pipeline to maintain.

```mermaid
flowchart LR
  N0[Raw URL] --> N1[Characters + features] --> N2[Two branches] --> N3[Fusion] --> N4[Calibration] --> N5[Prediction]
```

* Implementation: Keras
* Input: 95 numerical columns, sequence length 128, vocabulary 91
* Output: malicious score (probability, then calibrated)
* Artifact: `dual_input_hybrid.keras` (2.28 MB)
* Training: 200,000 rows in 1224.8 s
* Selected hyperparameters: `{"embedding_dim": 64, "filters": 128, "kernel_size": 5, "lstm_units": 64, "numeric_units": [64, 32], "fusion_units": [128, 64], "dropout": 0.3, "learning_rate": 0.001, "max_epochs": 30, "optimizer": "adam", "loss": "binary_crossentropy", "max_len": 128, "vocab_size": 91}`
* Trainable and non-trainable parameters: 183,137
* Best epoch 6 of 9 (selected by validation PR-AUC)

| layer | type | output shape | parameters |
|---|---|---|---|
| characters | InputLayer | (None, 128) | 0 |
| char_embedding | Embedding | (None, 128, 64) | 5,824 |
| features | InputLayer | (None, 95) | 0 |
| conv | Conv1D | (None, 128, 128) | 41,088 |
| dense | Dense | (None, 64) | 6,144 |
| pool | MaxPooling1D | (None, 64, 128) | 0 |
| padding_mask | PooledPaddingMask | (None, 64) | 0 |
| batch_normalization | BatchNormalization | (None, 64) | 256 |
| bilstm | Bidirectional | (None, 128) | 98,816 |
| numeric_representation | Dense | (None, 32) | 2,080 |
| fusion | Concatenate | (None, 160) | 0 |
| dense_1 | Dense | (None, 128) | 20,608 |
| dropout | Dropout | (None, 128) | 0 |
| representation | Dense | (None, 64) | 8,256 |
| malicious_probability | Dense | (None, 1) | 65 |
