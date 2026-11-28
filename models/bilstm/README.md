# Character BiLSTM

Input: character ids (Pipeline B). Artifact: `artifacts/trained_models/bilstm.keras`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.bilstm.train --profile smoke
python -m models.bilstm.train --profile development
python -m models.bilstm.test
python -m models.bilstm.predict --url "https://example.com"
```
