# Hybrid CNN + BiLSTM

Input: character ids (Pipeline B). Artifact: `artifacts/trained_models/cnn_bilstm.keras`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.cnn_bilstm.train --profile smoke
python -m models.cnn_bilstm.train --profile development
python -m models.cnn_bilstm.test
python -m models.cnn_bilstm.predict --url "https://example.com"
```
