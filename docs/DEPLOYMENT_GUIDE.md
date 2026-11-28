# Local setup guide

The platform is designed to run on your own computer; no cloud service or container is needed.

## Requirements
Python 3.11, Node.js 20.19+ (24 used), about 8 GB RAM. macOS needs `brew install libomp`
for XGBoost; Debian/Ubuntu needs `libgomp1`.

## Local setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd frontend && npm ci && cd ..
```
`docs/requirements.lock.txt` records every installed version from the machine that produced the results.

Place the datasets at `data/raw/train_dataset.csv` and `data/raw/test_dataset.csv`, or set `SAFEURL_TRAIN_CSV` and
`SAFEURL_TEST_CSV`. They are needed for training and evaluation only, not for serving.

## Run the application
One command (on macOS, double-clicking `start.command` does the same):
```bash
.venv/bin/python -m scripts.start
```
It starts the API on port 8000 and the web page on port 5173, opens the browser, and stops both on Ctrl+C.
If you move the project folder, `source .venv/bin/activate` may no longer work; use `.venv/bin/python -m ...`
or recreate the environment.

Or run the two parts separately.
Terminal 1:
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Terminal 2:
```bash
npm --prefix frontend run dev
```
Open <http://localhost:5173>.

## Distributing model artifacts
The final models, preprocessing files, registry and result summaries are committed to Git (the largest file is about
35 MB, below GitHub's 100 MB limit), so a clone runs without the dataset or any training. After retraining, commit the
changed files in `artifacts/` and `evaluation/` together. Every retrain adds new binary copies to the Git history; if
the repository grows too large, move the models to a release asset or Git LFS. Checksums in
`artifacts/model_registry.json` are verified before any file is loaded. **Only load artifacts you created or trust:**
`.joblib` and `.keras` files can execute code.

## Google Colab and Kaggle
1. Locally: `python -m scripts.package_source` creates `safeurl_src.zip` (source only).
2. Colab: put the two CSV files in Google Drive, open `notebooks/00_colab_kaggle_master.ipynb`, run the setup cell and
   upload the zip when asked. Select a GPU runtime for the deep models.
3. Kaggle: create a notebook from the same file, attach the dataset
   `pilarpieiro/tabular-dataset-ready-for-malicious-url-detection` and a private dataset containing `safeurl_src.zip`,
   and enable the accelerator.
4. Set `PROFILE`, run all cells, download `safeurl_artifacts_<profile>.zip` and unzip it in the local project.

These notebooks have **not** been executed on Colab or Kaggle by this repository. Their package versions come from the
hosted runtime, so check that scikit-learn, XGBoost, TensorFlow and Keras versions match the local ones before loading
exported models.

## Notes on exposure
* The servers listen on your own computer only. There is no user authentication, so do not expose them to a network.
* The rate limiter is in memory and per process.
* A GPU is optional. Apple GPUs are not used (CPU TensorFlow on macOS); NVIDIA CUDA is not assumed anywhere.
* Only macOS has been tested. On Windows use `.venv\\Scripts\\python -m scripts.start`.

## Troubleshooting
| Symptom | Fix |
|---|---|
| `libomp.dylib` not found | `brew install libomp` |
| `SchemaMismatchError` | feature code changed after training; re-run preprocessing and training |
| `Checksum mismatch` | artifact changed; retrain or restore a version with `training.retrain rollback` |
| API reports `model_unavailable` | run `python -m training.finalize --profile development` |
| Frontend cannot reach backend | start the backend on port 8000 or set `VITE_BACKEND_URL` |
| Out of memory | use the smoke profile or reduce `samples` in `configs/development.yaml` |
| Training interrupted | run the same command again; finished models are skipped and neural networks resume |
