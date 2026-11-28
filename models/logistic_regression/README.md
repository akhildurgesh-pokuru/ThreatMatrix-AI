# Logistic Regression

Input: numerical lexical features (Pipeline A). Artifact: `artifacts/trained_models/logistic_regression.joblib`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.logistic_regression.train --profile smoke
python -m models.logistic_regression.train --profile development
python -m models.logistic_regression.test
python -m models.logistic_regression.predict --url "https://example.com"
```
