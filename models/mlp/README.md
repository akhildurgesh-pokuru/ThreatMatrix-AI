# Multilayer Perceptron

Input: numerical lexical features (Pipeline A). Artifact: `artifacts/trained_models/mlp.keras`.

| File | Purpose |
|---|---|
| `architecture.py` | model construction |
| `train.py` | training and saving |
| `test.py` | held-out evaluation of the saved model |
| `predict.py` | prediction for a new URL |
| `config.yaml` | hyperparameters and search candidates |

```bash
python -m models.mlp.train --profile smoke
python -m models.mlp.train --profile development
python -m models.mlp.test
python -m models.mlp.predict --url "https://example.com"
```
