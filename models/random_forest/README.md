# Random Forest

Input: numerical lexical features (Pipeline A). Artifact: `artifacts/trained_models/random_forest.joblib`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.random_forest.train --profile smoke
python -m models.random_forest.train --profile development
python -m models.random_forest.test
python -m models.random_forest.predict --url "https://example.com"
```
