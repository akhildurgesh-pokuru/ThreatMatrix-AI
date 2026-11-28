# Character CNN

Input: character ids (Pipeline B). Artifact: `artifacts/trained_models/cnn.keras`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.cnn.train --profile smoke
python -m models.cnn.train --profile development
python -m models.cnn.test
python -m models.cnn.predict --url "https://example.com"
```
