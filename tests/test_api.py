from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.config.settings import get_pipeline_config, get_settings
from app.db.database import open_database
from app.db.models import ArticleStub, EventLevel, ExtractionResult, RunStatus, ScoreResult, SentimentLabel
from app.db.repository import Repository


async def _seed(db_path: str) -> dict:
    async with open_database(db_path) as conn:
        repo = Repository(conn)
        qid_ja = await repo.upsert_query("日本銀行 金融政策", "JP", "ja")
        qid_hu = await repo.upsert_query("Magyar Nemzeti Bank", "HU", "hu")
        run_id = await repo.create_run(queries_total=2)

        # a fully scored, positive JA article
        a1 = await repo.claim_article(
            ArticleStub(
                run_id=run_id, query_id=qid_ja, url_canonical="https://www.nikkei.com/a", url_hash="h1",
                title="stub title", publisher="Nikkei", published_at="2026-07-15T09:10:00+00:00",
            )
        )
        await repo.update_extraction(
            a1, ExtractionResult(text="t" * 300, content_hash="c1", language="ja", title="日本銀行、金融政策を維持")
        )
        await repo.save_scores(
            a1,
            ScoreResult(
                relevance_cosine=0.7, relevance_llm=0.9, relevance_final=0.83,
                sentiment_llm=0.5, sentiment_final=0.4, label=SentimentLabel.POSITIVE,
                model_chat="gpt-4o-mini", model_embedding="text-embedding-3-small",
            ),
        )

        # a fully scored, negative HU article
        a2 = await repo.claim_article(
            ArticleStub(run_id=run_id, query_id=qid_hu, url_canonical="https://www.portfolio.hu/b", url_hash="h2")
        )
        await repo.update_extraction(a2, ExtractionResult(text="t" * 300, content_hash="c2", language="hu"))
        await repo.save_scores(
            a2,
            ScoreResult(
                relevance_cosine=0.5, relevance_llm=0.6, relevance_final=0.57,
                sentiment_llm=-0.6, sentiment_final=-0.34, label=SentimentLabel.NEGATIVE,
                model_chat="gpt-4o-mini", model_embedding="text-embedding-3-small",
            ),
        )

        # a low-relevance neutral JA article
        a3 = await repo.claim_article(
            ArticleStub(run_id=run_id, query_id=qid_ja, url_canonical="https://example.jp/c", url_hash="h3")
        )
        await repo.update_extraction(a3, ExtractionResult(text="t" * 300, content_hash="c3", language="ja"))
        await repo.save_scores(
            a3,
            ScoreResult(
                relevance_cosine=0.1, relevance_llm=0.05, relevance_final=0.07,
                sentiment_llm=0.0, sentiment_final=0.0, label=SentimentLabel.NEUTRAL,
                model_chat="gpt-4o-mini", model_embedding="text-embedding-3-small",
            ),
        )

        # a dropped article -- must never appear via /articles
        dropped = await repo.claim_article(
            ArticleStub(run_id=run_id, query_id=qid_ja, url_canonical="https://example.jp/d", url_hash="h4")
        )
        from app.db.models import ExtractionStatus

        await repo.mark_status(dropped, ExtractionStatus.DROPPED)

        # extraction_status='ok' but scoring hasn't finished yet (the worker
        # sets 'ok' before it embeds/dedups/scores -- a real window since
        # worker and api are separate processes on the same live DB). Must
        # not appear via /articles, and must not 500 the API.
        mid_processing = await repo.claim_article(
            ArticleStub(run_id=run_id, query_id=qid_ja, url_canonical="https://example.jp/e", url_hash="h5")
        )
        await repo.update_extraction(
            mid_processing, ExtractionResult(text="t" * 300, content_hash="c5", language="ja")
        )

        await repo.log_event("run", EventLevel.INFO, "run started", run_id=run_id)
        await repo.finish_run(run_id, RunStatus.COMPLETED, discovered=5, stored=3, dropped=1, duplicate=0)

        return {"run_id": run_id, "qid_ja": qid_ja, "qid_hu": qid_hu}


@pytest.fixture
def client(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test.db")
    monkeypatch.setenv("DB_PATH", db_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("CONFIG_PATH", "config.yaml")
    get_settings.cache_clear()
    get_pipeline_config.cache_clear()

    seeded = asyncio.run(_seed(db_path))

    from app.api.main import app

    with TestClient(app) as test_client:
        test_client.seeded = seeded  # type: ignore[attr-defined]
        yield test_client

    get_settings.cache_clear()
    get_pipeline_config.cache_clear()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_queries(client):
    resp = client.get("/queries")
    assert resp.status_code == 200
    queries = {q["query"] for q in resp.json()}
    assert queries == {"日本銀行 金融政策", "Magyar Nemzeti Bank"}


def test_list_articles_matches_assignment_shape(client):
    resp = client.get("/articles")
    assert resp.status_code == 200
    body = resp.json()
    # excludes both the dropped article and the one mid-processing (extraction
    # 'ok' but not scored yet) -- neither may appear, and neither may 500.
    assert len(body) == 3
    assert all(a["article"]["url"] != "https://example.jp/e" for a in body)

    item = next(a for a in body if a["article"]["url"] == "https://www.nikkei.com/a")
    assert item["query"] == "日本銀行 金融政策"
    assert item["article"]["title"] == "日本銀行、金融政策を維持"
    assert item["article"]["publisher"] == "Nikkei"
    assert item["article"]["language"] == "ja"
    assert item["relevance"]["score"] == pytest.approx(0.83)
    assert item["sentiment"]["label"] == "Positive"
    assert item["sentiment"]["score"] == pytest.approx(0.4)
    # sub-scores are additive, transparency fields
    assert item["relevance"]["cosine"] == pytest.approx(0.7)
    assert item["relevance"]["llm"] == pytest.approx(0.9)


def test_list_articles_filters_by_query_text(client):
    resp = client.get("/articles", params={"query": "Magyar Nemzeti Bank"})
    body = resp.json()
    assert len(body) == 1
    assert body[0]["article"]["url"] == "https://www.portfolio.hu/b"


def test_list_articles_filters_by_language(client):
    resp = client.get("/articles", params={"language": "hu"})
    body = resp.json()
    assert len(body) == 1
    assert body[0]["article"]["language"] == "hu"


def test_list_articles_filters_by_label(client):
    resp = client.get("/articles", params={"label": "Negative"})
    body = resp.json()
    assert len(body) == 1
    assert body[0]["sentiment"]["label"] == "Negative"


def test_list_articles_filters_by_min_relevance(client):
    resp = client.get("/articles", params={"min_relevance": 0.5})
    body = resp.json()
    assert len(body) == 2
    assert all(a["relevance"]["score"] >= 0.5 for a in body)


def test_list_articles_respects_limit(client):
    resp = client.get("/articles", params={"limit": 1})
    assert len(resp.json()) == 1


def test_list_runs(client):
    resp = client.get("/runs")
    assert resp.status_code == 200
    runs = resp.json()
    assert len(runs) == 1
    assert runs[0]["status"] == "completed"
    assert runs[0]["articles_stored"] == 3


def test_get_run_by_id(client):
    run_id = client.seeded["run_id"]
    resp = client.get(f"/runs/{run_id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == run_id


def test_get_run_404_for_unknown_id(client):
    resp = client.get("/runs/999999")
    assert resp.status_code == 404


def test_list_run_events(client):
    run_id = client.seeded["run_id"]
    resp = client.get(f"/runs/{run_id}/events")
    assert resp.status_code == 200
    events = resp.json()
    assert any(e["message"] == "run started" for e in events)


def test_list_run_events_404_for_unknown_run(client):
    resp = client.get("/runs/999999/events")
    assert resp.status_code == 404
