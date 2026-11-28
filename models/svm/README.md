# Linear SVM

Input: numerical lexical features (Pipeline A). Artifact: `artifacts/trained_models/svm.joblib`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.svm.train --profile smoke
python -m models.svm.train --profile development
python -m models.svm.test
python -m models.svm.predict --url "https://example.com"
```
