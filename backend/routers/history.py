from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

router = APIRouter(prefix="/api/history", tags=["scan history"])


def _service(request: Request):
    if not request.app.state.settings.history_enabled:
        raise HTTPException(403, "Scan history is disabled on this server.")
    return request.app.state.history


def _filters(model_id, prediction, date_from, date_to, search):
    return {"model_id": model_id, "prediction": prediction, "date_from": date_from, "date_to": date_to,
            "search": search}


@router.get("")
def list_history(request: Request, model_id: str | None = Query(None, max_length=64),
                 prediction: Literal["benign", "malicious"] | None = None, date_from: date | None = None,
                 date_to: date | None = None, search: str | None = Query(None, max_length=200),
                 limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    return _service(request).list(limit=limit, offset=offset,
                                  **_filters(model_id, prediction, date_from, date_to, search))


@router.get("/export")
def export(request: Request, model_id: str | None = Query(None, max_length=64),
           prediction: Literal["benign", "malicious"] | None = None, date_from: date | None = None,
           date_to: date | None = None, search: str | None = Query(None, max_length=200)):
    text = _service(request).export_csv(**_filters(model_id, prediction, date_from, date_to, search))
    return Response(text, media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="safeurl_history.csv"'})


@router.delete("")
def clear(request: Request):
    return {"deleted": _service(request).delete()}


@router.delete("/{record_id}")
def delete_one(record_id: int, request: Request):
    if not _service(request).delete(record_id):
        raise HTTPException(404, "No such record.")
    return {"deleted": 1}
