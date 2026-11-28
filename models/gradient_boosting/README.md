# Gradient Boosting (HistGradientBoosting)

Input: numerical lexical features (Pipeline A). Artifact: `artifacts/trained_models/gradient_boosting.joblib`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.gradient_boosting.train --profile smoke
python -m models.gradient_boosting.train --profile development
python -m models.gradient_boosting.test
python -m models.gradient_boosting.predict --url "https://example.com"
```
