"""Records stage status in project_status.json and an append-only experiment log."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from preprocessing.data_loader import ROOT

try:
    import fcntl
except ImportError:  # Windows: single-user runs proceed without the inter-process lock
    fcntl = None

STATUS_PATH = ROOT / "project_status.json"
LOG_PATH = ROOT / "logs" / "experiments.jsonl"
STATUSES = ("Pending", "In progress", "Completed", "Failed", "Blocked", "Partially completed")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_status() -> dict:
    if STATUS_PATH.exists():
        return json.loads(STATUS_PATH.read_text())
    return {"project": "SafeURL-AI", "updated": now(), "phases": {}, "runs": {}}


def _update(section: str, key: str, value: dict) -> None:
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATUS_PATH.with_suffix(".lock"), "w") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        data = read_status()
        data.setdefault(section, {}).setdefault(key, {}).update(value, updated=now())
        data["updated"] = now()
        tmp = STATUS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(STATUS_PATH)


def set_run(profile: str, stage: str, status: str, **extra) -> None:
    if status not in STATUSES:
        raise ValueError(f"Unknown status: {status}")
    _update("runs", f"{profile}:{stage}", {"status": status, **extra})


def set_phase(number: int, name: str, status: str, **extra) -> None:
    if status not in STATUSES:
        raise ValueError(f"Unknown status: {status}")
    _update("phases", f"{number:02d}", {"name": name, "status": status, **extra})


def log_event(event: str, **payload) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": now(), "event": event, **payload}, default=str) + "\n")


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
        return False
