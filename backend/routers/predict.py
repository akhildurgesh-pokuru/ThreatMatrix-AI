from __future__ import annotations

import asyncio
import logging
import uuid

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from backend.schemas import (ErrorResponse, ExplainRequest, FeaturesRequest, PredictAllRequest,
                             PredictAllResponse, PredictRequest, PredictionResponse)
from inference.predictor import ModelError
from preprocessing.url_parser import URLValidationError, redact_url

log = logging.getLogger("safeurl.api")
router = APIRouter(prefix="/api", tags=["analysis"],
                   responses={c: {"model": ErrorResponse} for c in (404, 422, 429, 500, 503, 504)})


class AnalysisError(RuntimeError):
    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


async def _run(request: Request, failure: str, fn, *args):
    try:
        return await asyncio.wait_for(run_in_threadpool(fn, *args),
                                      timeout=request.app.state.settings.request_timeout_seconds)
    except (URLValidationError, ModelError):
        raise
    except asyncio.TimeoutError as exc:
        raise AnalysisError("timeout", "The analysis took too long.", 504) from exc
    except Exception as exc:
        # Only the exception type is logged: messages could contain the submitted URL.
        log.error("%s: %s", failure, type(exc).__name__)
        raise AnalysisError(failure, "The analysis could not be completed.", 500) from exc


def _save(request: Request, wanted: bool, url: str, result: dict | None) -> bool:
    if not (wanted and result and request.app.state.settings.history_enabled):
        return False
    try:
        request.app.state.history.add(url, result)
        return True
    except Exception as exc:  # a storage problem must not hide a computed prediction
        log.error("history write failed: %s", type(exc).__name__)
        return False


@router.post("/predict", response_model=PredictionResponse)
async def predict(body: PredictRequest, request: Request):
    result = await _run(request, "prediction_failed", request.app.state.inference.predict, body.url, body.model_id)
    saved = _save(request, body.save_history, body.url, result)
    log.info("predict model=%s url=%s", result["model_id"], redact_url(body.url)[:120])
    return {"request_id": str(uuid.uuid4()), "url": body.url, "saved_to_history": saved, **result}


@router.post("/predict/all", response_model=PredictAllResponse)
async def predict_all(body: PredictAllRequest, request: Request):
    result = await _run(request, "prediction_failed", request.app.state.inference.predict_all, body.url)
    saved = _save(request, body.save_history, body.url, result["default_result"])
    return {"request_id": str(uuid.uuid4()), "url": body.url, "saved_to_history": saved, **result}


@router.post("/explain")
async def explain(body: ExplainRequest, request: Request):
    result = await _run(request, "explanation_failed", request.app.state.inference.explain, body.url, body.model_id)
    return {"request_id": str(uuid.uuid4()), "url": body.url, **result}


@router.post("/features")
async def features(body: FeaturesRequest, request: Request):
    result = await _run(request, "feature_extraction_failed", request.app.state.inference.features, body.url)
    return {"request_id": str(uuid.uuid4()), "url": body.url, **result}
