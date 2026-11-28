## Application start-up
```bash
.venv/bin/python -m scripts.start
```
Web page: http://localhost:5173 · API documentation: http://127.0.0.1:8000/docs

## Artifact locations
`artifacts/trained_models/`, `artifacts/preprocessors/`, `artifacts/tokenizers/`, `artifacts/model_registry.json`,
`evaluation/metrics/`, `evaluation/plots/`, `evaluation/predictions/`, `evaluation/reports/`.

## Not completed or not verified
* The `full` training profile was not run; every model was trained on the 200,000-row development sample.
* Colab and Kaggle notebooks were generated but never executed.
* Docker deployment was removed at the project owner's request (local use only).
* Windows and Linux were not tested.
* Optional comparison experiments (RBF SVM, conventional GradientBoostingClassifier) were not implemented.
* The retraining command-line workflow (candidate, promote, rollback) has not been exercised on new labelled data.
* Hyperparameter experiments did not vary LSTM units, dropout, batch size or sequence length.
* One random seed; no significance tests.

## Known limitations and resource constraints
8 GB Apple M2, CPU only. Legitimate links with long paths or ID codes can be wrongly flagged with high probability
(dataset bias). Malicious bare domains are often missed. See PROJECT_LIMITATIONS.md and RESULTS_AND_DISCUSSION.md.

## Recommended next steps
1. Collect verified benign deep links and recent phishing URLs, then retrain with `training.retrain`.
2. Add a leave-one-source-out experiment to measure source bias directly.
3. Run the full profile on a high-memory GPU machine.
4. Repeat with several seeds and report variation.
