from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.worker.main as worker_main
from app.config.settings import get_pipeline_config, get_settings
from app.db.models import RunStatus
from app.worker.pipeline import RunCounters, RunSummary


def _make_fake_async_openai(should_fail: bool):
    class _Embeddings:
        async def create(self, model, input):  # noqa: A002
            if should_fail:
                raise RuntimeError("bad embedding model")
            return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])])

    class _Fake:
        def __init__(self, api_key=None):
            self.embeddings = _Embeddings()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    return _Fake


def _make_fake_chat_openai(should_fail: bool):
    class _Structured:
        async def ainvoke(self, messages):
            from app.scoring.graph import ArticleAssessment

            return ArticleAssessment(relevance=0.5, sentiment=0.0, reasoning="r")

    class _Fake:
        def __init__(self, model=None, api_key=None, temperature=0):
            pass

        async def ainvoke(self, prompt):
            if should_fail:
                raise RuntimeError("bad chat model")
            return SimpleNamespace(content="ok")

        def with_structured_output(self, schema):
            return _Structured()

    return _Fake


@pytest.fixture
def worker_env(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test.db")
    monkeypatch.setenv("DB_PATH", db_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("CONFIG_PATH", "config.yaml")
    get_settings.cache_clear()
    get_pipeline_config.cache_clear()
    yield db_path
    get_settings.cache_clear()
    get_pipeline_config.cache_clear()


def test_startup_succeeds_and_health_check_works(worker_env, monkeypatch):
    monkeypatch.setattr(worker_main, "AsyncOpenAI", _make_fake_async_openai(should_fail=False))
    monkeypatch.setattr(worker_main, "ChatOpenAI", _make_fake_chat_openai(should_fail=False))

    with TestClient(worker_main.app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


def test_startup_fails_fast_on_bad_embedding_model(worker_env, monkeypatch):
    monkeypatch.setattr(worker_main, "AsyncOpenAI", _make_fake_async_openai(should_fail=True))
    monkeypatch.setattr(worker_main, "ChatOpenAI", _make_fake_chat_openai(should_fail=False))

    with pytest.raises(RuntimeError, match="embedding model"):
        with TestClient(worker_main.app):
            pass


def test_startup_fails_fast_on_bad_chat_model(worker_env, monkeypatch):
    monkeypatch.setattr(worker_main, "AsyncOpenAI", _make_fake_async_openai(should_fail=False))
    monkeypatch.setattr(worker_main, "ChatOpenAI", _make_fake_chat_openai(should_fail=True))

    with pytest.raises(RuntimeError, match="chat model"):
        with TestClient(worker_main.app):
            pass


def test_runs_endpoint_triggers_pipeline_and_returns_summary(worker_env, monkeypatch):
    monkeypatch.setattr(worker_main, "AsyncOpenAI", _make_fake_async_openai(should_fail=False))
    monkeypatch.setattr(worker_main, "ChatOpenAI", _make_fake_chat_openai(should_fail=False))

    async def fake_run_pipeline(**kwargs):
        return RunSummary(
            run_id=42,
            status=RunStatus.COMPLETED,
            counters=RunCounters(discovered=5, stored=3, dropped=1, duplicate=1),
            queries_total=1,
            queries_failed=0,
        )

    monkeypatch.setattr(worker_main, "run_pipeline", fake_run_pipeline)

    with TestClient(worker_main.app) as client:
        resp = client.post("/runs")
        assert resp.status_code == 200
        assert resp.json() == {
            "run_id": 42,
            "status": "completed",
            "queries_total": 1,
            "queries_failed": 0,
            "discovered": 5,
            "stored": 3,
            "dropped": 1,
            "duplicate": 1,
        }
