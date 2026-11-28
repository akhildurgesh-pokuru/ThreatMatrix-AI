# Dual-Input Hybrid

Input: character ids and numerical features. Artifact: `artifacts/trained_models/dual_input_hybrid.keras`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.dual_input_hybrid.train --profile smoke
python -m models.dual_input_hybrid.train --profile development
python -m models.dual_input_hybrid.test
python -m models.dual_input_hybrid.predict --url "https://example.com"
```
