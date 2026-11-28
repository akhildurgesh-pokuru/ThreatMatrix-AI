from __future__ import annotations

import os
import socket

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pytest

import training.experiment_tracker as tracker
from training.training_utils import ALL_MODELS, profile_paths


@pytest.fixture(scope="session")
def tiny_artifacts(tmp_path_factory):
    """Train, calibrate and register all ten models on synthetic data in a temporary folder."""
    import importlib

    import training.finalize as finalize
    import training.runner as runner
    from tests.synthetic import prepared_data

    root = tmp_path_factory.mktemp("artifacts")
    patch = pytest.MonkeyPatch()
    patch.setenv("SAFEURL_ARTIFACT_ROOT", str(root))
    patch.setattr(tracker, "STATUS_PATH", root / "status.json")
    patch.setattr(tracker, "LOG_PATH", root / "log.jsonl")
    data = prepared_data(profile_paths("smoke"))
    patch.setattr(runner, "prepare_data", lambda *_a, **_k: data)
    patch.setattr(finalize, "prepare_data", lambda *_a, **_k: data)
    for model_id in ALL_MODELS:
        module = importlib.import_module(f"models.{model_id}.train")
        runner.train_model(model_id, module.fit, "smoke", force=True)
    finalize.finalize("smoke")
    yield {"root": root, "data": data}
    patch.undo()


@pytest.fixture(scope="session")
def client(tiny_artifacts):
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app

    settings = Settings(profile="smoke", database_url=f"sqlite:///{tiny_artifacts['root']}/test.db",
                        rate_limit_per_minute=0, preload_default_model=False, history_enabled=True)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def no_network(monkeypatch):
    """Fail the test if anything tries to resolve a name or open a connection."""
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise AssertionError(f"network access attempted: {args}")

    for name in ("getaddrinfo", "gethostbyname", "create_connection"):
        monkeypatch.setattr(socket, name, refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    yield attempts
    assert not attempts
