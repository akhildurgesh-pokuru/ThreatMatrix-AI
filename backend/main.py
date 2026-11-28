"""SafeURL-AI REST API.

Run with: uvicorn backend.main:app --host 127.0.0.1 --port 8000
The service never visits, resolves or downloads a submitted URL.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.config import Settings
from backend.database import make_session_factory
from backend.middleware.security import SecurityMiddleware
from backend.routers import history, info, predict
from backend.services.history import HistoryService
from backend.services.metrics import MetricsService
from inference.inference_service import InferenceService
from inference.predictor import ModelError
from preprocessing.url_parser import URLValidationError

VERSION = "1.0.0"
log = logging.getLogger("safeurl")
MODEL_STATUS = {"unknown_model": 404, "model_unavailable": 503, "corrupted_model": 500}


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.preload_default_model:
            try:
                app.state.inference.warm_up()
            except Exception as exc:
                log.warning("default model not preloaded: %s", type(exc).__name__)
        yield

    app = FastAPI(title="SafeURL-AI API", version=VERSION, lifespan=lifespan,
                  description="Malicious URL detection from the URL text only.")
    app.state.settings = settings
    app.state.inference = InferenceService(settings.profile)
    app.state.metrics = MetricsService(settings.profile)
    app.state.history = HistoryService(make_session_factory(settings.database_url))

    app.add_middleware(SecurityMiddleware, rate_limit_per_minute=settings.rate_limit_per_minute,
                       max_body_bytes=settings.max_body_bytes)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])

    @app.exception_handler(URLValidationError)
    async def _url_error(_: Request, exc: URLValidationError):
        return _error(422, exc.code, exc.message)

    @app.exception_handler(ModelError)
    async def _model_error(_: Request, exc: ModelError):
        return _error(MODEL_STATUS.get(exc.code, 500), exc.code, exc.message)

    @app.exception_handler(predict.AnalysisError)
    async def _analysis_error(_: Request, exc: predict.AnalysisError):
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _schema_error(_: Request, exc: RequestValidationError):
        # The offending input is deliberately not echoed back.
        fields = sorted({".".join(str(p) for p in e["loc"][1:]) or "body" for e in exc.errors()})
        return _error(422, "invalid_request", f"Invalid or missing field(s): {', '.join(fields)}.")

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        codes = {403: "forbidden", 404: "not_found", 405: "method_not_allowed", 503: "unavailable"}
        return _error(exc.status_code, codes.get(exc.status_code, "error"), str(exc.detail))

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        log.error("unhandled error: %s", type(exc).__name__)
        return _error(500, "internal_error", "An unexpected error occurred.")

    @app.get("/", tags=["service"])
    def root():
        return {"name": "SafeURL-AI", "version": VERSION, "docs": "/docs", "health": "/health"}

    @app.get("/health", tags=["service"])
    def health():
        try:
            registry = app.state.inference.predictor.registry()
            available = sum(bool(m.get("available")) for m in registry["models"].values())
            default = registry.get("default_model")
        except ModelError:
            available, default = 0, None
        return {"status": "ok" if available and default else "degraded", "models_available": available,
                "default_model": default, "profile": settings.profile, "version": VERSION}

    for router in (info.router, predict.router, history.router):
        app.include_router(router)
    return app


app = create_app()
