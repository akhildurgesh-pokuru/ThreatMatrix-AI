# API documentation

Base URL `http://127.0.0.1:8000`. Interactive documentation: `/docs` (Swagger) and `/redoc`.
Bodies are JSON. The service analyses URL text only; it never visits or resolves a URL.

## Endpoints
| Method and path | Purpose |
|---|---|
| `GET /` | service name and version |
| `GET /health` | `ok` or `degraded`, available model count, default model |
| `GET /api/models`, `GET /api/models/{id}` | registry entries |
| `GET /api/metrics`, `GET /api/metrics/{id}` | evaluation, training and calibration results (`status: pending` if absent) |
| `GET /api/comparison` | comparison table (404 until an evaluation exists) |
| `GET /api/curves` | ROC, precision-recall and reliability points |
| `GET /api/dataset`, `GET /api/overview` | dataset summary and dashboard data |
| `POST /api/predict` | one model |
| `POST /api/predict/all` | every available model |
| `POST /api/explain` | local explanation |
| `GET /api/explain/global/{id}` | global importance |
| `POST /api/features` | URL parts, lexical features, heuristic indicators |
| `GET /api/history` | filters `model_id`, `prediction`, `date_from`, `date_to`, `search`, `limit`, `offset` |
| `GET /api/history/export` | sanitised CSV, same filters |
| `DELETE /api/history`, `DELETE /api/history/{record_id}` | clear all / delete one |

Model ids: `logistic_regression`, `random_forest`, `svm`, `xgboost`, `gradient_boosting`, `mlp`, `cnn`, `bilstm`,
`cnn_bilstm`, `dual_input_hybrid`, and `ensemble` (prediction only).

## POST /api/predict
```json
{"url": "https://example.com", "model_id": "cnn_bilstm", "save_history": false}
```
`model_id` may be omitted to use the default model. Response fields (values are computed per request):

| Field | Meaning |
|---|---|
| `request_id`, `url` | identifier and the URL as sent |
| `analysed_form` | canonical text the model saw |
| `model_id`, `model_name`, `model_version` | model used |
| `prediction` | `benign` or `malicious` |
| `malicious_probability` | calibrated estimate between 0 and 1 |
| `risk_level`, `risk_bands` | `likely_safe`, `suspicious` or `likely_malicious` |
| `decision_threshold`, `calibration_method` | frozen at finalisation |
| `inference_time_ms` | preprocessing + inference + calibration |
| `explanation_available`, `saved_to_history`, `members` | extras |

## POST /api/predict/all
`{"url": "...", "save_history": false}` returns `default_model`, `default_result`, `results[]` (each with
`available`, and `error` when unavailable), `ensemble`, and `agreement` (vote counts, not a probability).

## POST /api/explain
`{"url": "...", "model_id": "xgboost"}` returns `method`, `unit`, `features[]`
(`feature`, `value`, `attribution`, `direction`, `description`), `characters[]`, `segments[]`, `branches` (dual model),
`prediction` and `indicators[]` (`type: "heuristic"`).

## Errors
Every error has the form `{"error": {"code": "...", "message": "..."}}`. Input is not echoed back.

| Status | Codes |
|---|---|
| 403 | `forbidden` (history disabled) |
| 404 | `unknown_model`, `not_found` |
| 411 / 413 | `length_required`, `payload_too_large` (over 16 KB) |
| 422 | `empty_url`, `missing_scheme`, `unsupported_scheme`, `url_too_long` (over 2048), `invalid_url`, `invalid_characters`, `invalid_request` |
| 429 | `rate_limited` (default 120 per minute per client; `Retry-After` header) |
| 500 | `corrupted_model`, `prediction_failed`, `explanation_failed`, `feature_extraction_failed`, `internal_error` |
| 503 | `model_unavailable` |
| 504 | `timeout` |

## Configuration
Environment variables are listed in `.env.example`.
