# XGBoost

Input: numerical lexical features (Pipeline A). Artifact: `artifacts/trained_models/xgboost.json`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.xgboost.train --profile smoke
python -m models.xgboost.train --profile development
python -m models.xgboost.test
python -m models.xgboost.predict --url "https://example.com"
```
