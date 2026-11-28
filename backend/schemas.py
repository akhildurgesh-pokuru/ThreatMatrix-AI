from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    # The schema limit is a coarse guard; precise URL rules live in url_parser.validate_user_url.
    url: str = Field(..., max_length=8192, examples=["https://example.com/login"])


class PredictRequest(_Request):
    model_id: str | None = Field(None, max_length=64, description="Omit to use the default model")
    save_history: bool = False


class PredictAllRequest(_Request):
    save_history: bool = False


class ExplainRequest(_Request):
    model_id: str | None = Field(None, max_length=64)


class FeaturesRequest(_Request):
    pass


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    request_id: str
    url: str
    analysed_form: str
    model_id: str
    model_name: str
    model_version: str
    prediction: str
    malicious_probability: float | None
    risk_level: str
    decision_threshold: float | None
    risk_bands: dict[str, float]
    inference_time_ms: float | None
    calibration_method: str | None
    explanation_available: bool
    members: dict[str, float] | None = None
    saved_to_history: bool = False


class PredictAllResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    request_id: str
    url: str
    analysed_form: str
    default_model: str | None
    default_result: dict[str, Any] | None
    results: list[dict[str, Any]]
    ensemble: dict[str, Any] | None
    agreement: dict[str, Any]
    saved_to_history: bool = False


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
    request_id: str | None = None
