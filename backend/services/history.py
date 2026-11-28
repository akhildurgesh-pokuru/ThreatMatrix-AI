"""History queries. All filters go through the ORM, so values are always bound parameters."""
from __future__ import annotations

import csv
import io
from datetime import date, datetime, time, timedelta

from sqlalchemy import delete, func, select

from backend.database import ScanRecord
from preprocessing.url_parser import redact_url


def to_dict(r: ScanRecord) -> dict:
    return {"id": r.id, "timestamp": r.timestamp.isoformat(timespec="seconds") + "Z", "url": r.redacted_url,
            "model_id": r.model_id, "model_version": r.model_version, "prediction": r.prediction,
            "malicious_probability": r.malicious_probability, "risk_level": r.risk_level,
            "inference_time_ms": r.inference_time_ms}


class HistoryService:
    def __init__(self, sessions):
        self.sessions = sessions

    def add(self, url: str, result: dict) -> None:
        with self.sessions() as s:
            s.add(ScanRecord(redacted_url=redact_url(url)[:2200], model_id=result["model_id"],
                             model_version=result["model_version"], prediction=result["prediction"],
                             malicious_probability=result.get("malicious_probability"),
                             risk_level=result["risk_level"], inference_time_ms=result.get("inference_time_ms")))
            s.commit()

    def _query(self, model_id=None, prediction=None, date_from: date | None = None, date_to: date | None = None,
               search: str | None = None):
        q = select(ScanRecord)
        if model_id:
            q = q.where(ScanRecord.model_id == model_id)
        if prediction:
            q = q.where(ScanRecord.prediction == prediction)
        if date_from:
            q = q.where(ScanRecord.timestamp >= datetime.combine(date_from, time.min))
        if date_to:
            q = q.where(ScanRecord.timestamp < datetime.combine(date_to, time.min) + timedelta(days=1))
        if search:
            q = q.where(ScanRecord.redacted_url.contains(search, autoescape=True))
        return q

    def list(self, limit: int = 100, offset: int = 0, **filters) -> dict:
        with self.sessions() as s:
            query = self._query(**filters)
            total = s.scalar(select(func.count()).select_from(query.subquery()))
            rows = s.scalars(query.order_by(ScanRecord.timestamp.desc(), ScanRecord.id.desc())
                             .limit(limit).offset(offset)).all()
            return {"total": total, "items": [to_dict(r) for r in rows]}

    def count(self) -> int:
        with self.sessions() as s:
            return s.scalar(select(func.count(ScanRecord.id)))

    def delete(self, record_id: int | None = None) -> int:
        with self.sessions() as s:
            statement = delete(ScanRecord)
            if record_id is not None:
                statement = statement.where(ScanRecord.id == record_id)
            removed = s.execute(statement).rowcount
            s.commit()
            return removed

    def export_csv(self, **filters) -> str:
        items = self.list(limit=100_000, **filters)["items"]
        out = io.StringIO()
        columns = ["id", "timestamp", "url", "model_id", "model_version", "prediction",
                   "malicious_probability", "risk_level", "inference_time_ms"]
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for item in items:
            # Prevent spreadsheet formula injection from user-controlled text.
            writer.writerow({k: ("'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v)
                             for k, v in item.items()})
        return out.getvalue()
