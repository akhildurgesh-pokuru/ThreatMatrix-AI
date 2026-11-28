# SafeURL-AI

**Detection of Malicious URLs Using a Hybrid Data-Driven Adaptable Framework**
Intelligent Malicious URL Detection and Explainable AI Platform (final-year B.Tech CSE research project).

A user enters an `http(s)` URL; independently trained models classify it from its text alone, with calibrated
probabilities, explanations and model comparison. **The URL is never visited.** A prediction is not a safety guarantee.

## Problem and motivation
Phishing and malware links change faster than blacklists. This project studies whether lexical features, character-level
deep learning and a hybrid CNN + BiLSTM can detect them, how well they generalise to unseen domains, and why they decide
what they decide.

## Research reference
*Detection of Malicious URLs Using a Hybrid Data-driven Adaptable Framework*, AICAPS 2026,
DOI 10.1109/AICAPS68631.2026.11452850. This is a research-inspired adaptation on a different dataset; the paper's
accuracy figures (which disagree with each other) are not reproduced or claimed. See
[docs/RESEARCH_ANALYSIS.md](docs/RESEARCH_ANALYSIS.md).

## Objectives and features
* Leakage-safe data pipeline over about 8.4 million URLs, with an audit of dataset bias.
* Nine mandatory models plus a dual-input extension, each with its own train, test and predict script.
* Calibration, validation-chosen thresholds, held-out and unseen-domain evaluation.
* SHAP, coefficients, integrated gradients and character occlusion.
* FastAPI backend, opt-in redacted history, React dashboard, retraining with rollback, tests, notebooks.

## Architecture
```
URL -> validation -> canonical form -+-> lexical features -> LR / RF / SVM / XGBoost / HistGB / MLP --+
                                     +-> character ids ----> CNN / BiLSTM / CNN+BiLSTM ---------------+-> calibration
                                     +-> both -------------> dual-input hybrid -----------------------+   -> threshold
React <-> FastAPI <-> model registry + inference engine + explanations <-> SQLite (opt-in history)
```

## Technology
Python 3.11, pandas, PyArrow, DuckDB, scikit-learn, XGBoost, TensorFlow/Keras, SHAP, Matplotlib, FastAPI, SQLAlchemy,
SQLite, React, TypeScript, Vite, Tailwind CSS, Recharts, pytest, Vitest.

## Dataset
[Kaggle: tabular dataset ready for malicious URL detection](https://www.kaggle.com/datasets/pilarpieiro/tabular-dataset-ready-for-malicious-url-detection).
Labels: 0 benign, 1 malicious. Put the files in `data/raw/`. Details and bias risks:
[description](docs/DATASET_DESCRIPTION.md), [audit](docs/DATASET_AUDIT.md), [features](docs/FEATURE_DICTIONARY.md).

## Run on another computer
The trained models are included in the repository, so **no dataset and no training are needed**.

Install first: [Python 3.11](https://www.python.org/downloads/) (**3.13 and 3.10 do not work**),
[Node.js](https://nodejs.org) 22 or newer, and Git. On macOS also run `brew install libomp`.

macOS (Apple silicon) or Linux:
```bash
git clone https://github.com/akhildurgesh-pokuru/URL-AI.git
cd URL-AI
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m scripts.start
```
Windows (PowerShell):
```powershell
git clone https://github.com/akhildurgesh-pokuru/URL-AI.git
cd URL-AI
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m scripts.start
```
The first start also installs the web page packages. Open <http://localhost:5173>. Later runs need only the last
command. Tested on macOS with Apple silicon; Linux and Windows are not yet tested, and Intel Macs are not supported
by this TensorFlow version.

## Setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd frontend && npm ci && cd ..
```
macOS also needs `brew install libomp`.

## Commands
| Task | Command |
|---|---|
| Environment check | `python -m scripts.setup_environment --check` |
| Dataset audit | `python -m preprocessing.data_audit` |
| Preprocessing | `python -m preprocessing.prepare` |
| Train one model | `python -m models.cnn_bilstm.train --profile development` |
| Train all | `python -m training.train_all --profile development --include-optional` |
| Calibrate and select thresholds | `python -m training.finalize --profile development` |
| Test one model | `python -m models.cnn_bilstm.test` |
| Evaluate all | `python -m evaluation.evaluate_all --profile development` |
| Compare / plot | `python -m evaluation.compare_models` / `python -m evaluation.visualization` |
| Global explanations | `python -m explainability.generate_global` |
| Predict | `python -m models.xgboost.predict --url "https://example.com"` |
| Whole pipeline | `python -m scripts.run_pipeline --profile development --include-optional --final-eval` |
| Verify project | `python -m scripts.verify_project --profile development --run-tests` |
| Retraining workflow | `python -m training.retrain --help` |

`--force` retrains; without it finished runs are skipped and interrupted neural runs resume. Profiles: `smoke`
(10,000 rows, pipeline check), `development` (200,000 rows, reported results), `full` (not run on this machine).

## Run the application
The platform runs entirely on your own computer. One command starts the backend and the web page, and opens the browser
(on macOS you can also double-click `start.command`):
```bash
.venv/bin/python -m scripts.start
```
Press Ctrl+C to stop. To run the two parts separately:
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
```bash
npm --prefix frontend run dev
```
Open <http://localhost:5173> (API docs at <http://127.0.0.1:8000/docs>).
See the [local setup guide](docs/DEPLOYMENT_GUIDE.md).

## Models and saved artifacts
`artifacts/trained_models/` holds `*.joblib`, `xgboost.json` and `*.keras` files with `*.meta.json` and
`*.calibration.json`; preprocessing is in `artifacts/preprocessors/` and `artifacts/tokenizers/`; the registry is
`artifacts/model_registry.json`. See [architectures](docs/MODEL_ARCHITECTURES.md).

## Performance
Measured results, per-source analysis and discussion: [docs/RESULTS_AND_DISCUSSION.md](docs/RESULTS_AND_DISCUSSION.md);
plots in `evaluation/plots/`. Read the [limitations](docs/PROJECT_LIMITATIONS.md) alongside the numbers: the dataset's
sources are almost all single-class, so test scores overstate real-world accuracy.

## Folder structure
```
configs/ data/ preprocessing/ models/<name>/ training/ evaluation/ explainability/ inference/
backend/ frontend/ notebooks/ scripts/ tests/ docs/ artifacts/ research/
```

## Explainable AI
Local and global explanations appear in the *Explainable AI* page and `evaluation/plots/explainability/`. Rule-based
warnings are labelled separately. Details: [methodology](docs/METHODOLOGY.md#9-explainability).

## Security and privacy
No DNS, HTTP requests, redirects or page loads for submitted URLs; strict validation and size limits; restricted CORS;
rate limiting; checksums before loading models; history is opt-in and redacted; no upload or training endpoints; no
secrets in the repository. There is no user authentication, so keep the server local.

## Troubleshooting
See the table in the [deployment guide](docs/DEPLOYMENT_GUIDE.md#troubleshooting).

## Limitations and future work
URL text only, biased data sources, sample-based training, drift, no adversarial testing. Next: balanced time-split data
with realistic benign deep links, full-data GPU training, character transformers, repeated seeds.

## Documentation
[API](docs/API_DOCUMENTATION.md) · [Methodology](docs/METHODOLOGY.md) · [Progress](docs/DEVELOPMENT_PROGRESS.md) ·
[Verification report](docs/FINAL_VERIFICATION_REPORT.md) · [Viva preparation](docs/VIVA_PREPARATION.md)

## Suggested Git commits
Project initialisation; dataset audit; preprocessing; classical models; deep models; evaluation; explainability;
backend; frontend; integration; testing; local setup and documentation. Nothing is pushed to any remote.
