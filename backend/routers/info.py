from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from inference.predictor import ModelError
from preprocessing.data_loader import load_config
from training.training_utils import ALL_MODELS

router = APIRouter(prefix="/api", tags=["models and results"])


def _registry(request: Request) -> dict | None:
    try:
        return request.app.state.inference.predictor.registry()
    except ModelError:
        return None


@router.get("/models")
def models(request: Request):
    registry = _registry(request)
    if registry is None:
        return {"profile": request.app.state.settings.profile, "default_model": None, "models": [], "ensemble": None}
    slim = [{k: v for k, v in m.items() if k not in ("layers", "hyperparameters")}
            for m in registry["models"].values()]
    return {"profile": registry["profile"], "default_model": registry["default_model"],
            "default_model_reason": registry["default_model_reason"], "models": slim,
            "ensemble": registry["ensemble"] and {k: v for k, v in registry["ensemble"].items() if k != "trials"}}


@router.get("/models/{model_id}")
def model_detail(model_id: str, request: Request):
    if model_id not in ALL_MODELS:
        raise HTTPException(404, "Unknown model identifier.")
    registry = _registry(request)
    if registry is None:
        raise HTTPException(503, "No model registry is available.")
    return registry["models"][model_id]


@router.get("/metrics")
def metrics(request: Request):
    return request.app.state.metrics.all_reports()


@router.get("/metrics/{model_id}")
def model_metrics(model_id: str, request: Request):
    try:
        return request.app.state.metrics.model_report(model_id)
    except KeyError:
        raise HTTPException(404, "Unknown model identifier.") from None


@router.get("/curves")
def curves(request: Request):
    return request.app.state.metrics.curves()


@router.get("/comparison")
def comparison(request: Request):
    result = request.app.state.metrics.comparison()
    if result is None:
        raise HTTPException(404, "No comparison yet. Run the evaluation first.")
    return result


@router.get("/explain/global/{model_id}")
def global_explanation(model_id: str, request: Request):
    try:
        result = request.app.state.metrics.global_explanation(model_id)
    except KeyError:
        raise HTTPException(404, "Unknown model identifier.") from None
    if result is None:
        raise HTTPException(404, "Global importance has not been computed for this model.")
    return result


@router.get("/dataset")
def dataset(request: Request):
    return request.app.state.metrics.dataset()


@router.get("/overview")
def overview(request: Request):
    settings = request.app.state.settings
    registry = _registry(request)
    available = [m for m in (registry or {}).get("models", {}).values() if m.get("available")]
    project = load_config("project")
    return {"project": project, "profile": settings.profile,
            "models_available": len(available), "models_total": len(ALL_MODELS),
            "default_model": (registry or {}).get("default_model"),
            "default_model_reason": (registry or {}).get("default_model_reason"),
            "comparison": request.app.state.metrics.comparison(),
            "dataset": request.app.state.metrics.dataset(),
            "history_enabled": settings.history_enabled,
            "total_scans": request.app.state.history.count() if settings.history_enabled else None}
