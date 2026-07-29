from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest
import respx

from app.config.settings import DedupConfig, ExtractionConfig, ModelsConfig, ScoringConfig
from app.db.models import ArticleStub, EventLevel, ExtractionResult, ExtractionStatus
from app.scoring.graph import ArticleAssessment, build_scoring_graph
from app.worker.article_processor import ArticleOutcome, process_one_article

FIXTURES = Path(__file__).parent / "fixtures"

FAST_EXTRACTION_CFG = ExtractionConfig(max_retries=2, backoff_base_sec=0.01, timeout_sec=5.0, min_text_chars=250)
DEDUP_CFG = DedupConfig(near_duplicate_threshold=0.92)
SCORING_CFG = ScoringConfig()
MODELS_CFG = ModelsConfig(chat="gpt-4o-mini", embedding="text-embedding-3-small", validate_on_startup=False)


class _FakeEmbeddingsAPI:
    def __init__(self, vector: list[float] | None = None, raise_error: bool = False) -> None:
        self._vector = vector or [1.0, 0.0]
        self._raise = raise_error

    async def create(self, model: str, input: str):  # noqa: A002
        if self._raise:
            raise RuntimeError("embedding API unavailable")
        from types import SimpleNamespace

        return SimpleNamespace(data=[SimpleNamespace(embedding=self._vector)])


class _FakeEmbedClient:
    def __init__(self, vector: list[float] | None = None, raise_error: bool = False) -> None:
        self.embeddings = _FakeEmbeddingsAPI(vector, raise_error)


class _FakeStructuredRunnable:
    def __init__(self, result: ArticleAssessment) -> None:
        self._result = result

    async def ainvoke(self, messages):
        return self._result


class _FakeChatModel:
    def __init__(self, result: ArticleAssessment) -> None:
        self._structured = _FakeStructuredRunnable(result)

    def with_structured_output(self, schema):
        return self._structured


def _fake_graph(relevance: float = 0.9, sentiment: float = 0.5):
    return build_scoring_graph(_FakeChatModel(ArticleAssessment(relevance=relevance, sentiment=sentiment, reasoning="r")))


async def _claim(repo, run_id, query_id, url, url_hash):
    return await repo.claim_article(ArticleStub(run_id=run_id, query_id=query_id, url_canonical=url, url_hash=url_hash))


@pytest.mark.asyncio
@respx.mock
async def test_process_one_article_stores_on_success(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    article_id = await _claim(repo, run_id, qid, "https://www.nikkei.com/a", "h1")

    html = (FIXTURES / "article_ja.html").read_text(encoding="utf-8")
    respx.get("https://www.nikkei.com/a").mock(return_value=httpx.Response(200, text=html))

    async with httpx.AsyncClient() as http_client:
        outcome = await process_one_article(
            repo=repo,
            http_client=http_client,
            embed_client=_FakeEmbedClient(vector=[1.0, 0.0]),
            chat_graph=_fake_graph(relevance=0.9, sentiment=0.5),
            run_id=run_id,
            query_id=qid,
            query_text="日本銀行 金融政策",
            query_embedding=np.array([1.0, 0.0], dtype=np.float32),
            article_id=article_id,
            url="https://www.nikkei.com/a",
            fallback_title=None,
            extraction_cfg=FAST_EXTRACTION_CFG,
            dedup_cfg=DEDUP_CFG,
            scoring_cfg=SCORING_CFG,
            models_cfg=MODELS_CFG,
        )

    assert outcome == ArticleOutcome.STORED
    article = await repo.get_article(article_id)
    assert article["extraction_status"] == ExtractionStatus.OK.value
    rows = await repo.list_articles(query_id=qid)
    assert len(rows) == 1
    assert rows[0]["relevance_llm"] == 0.9


@pytest.mark.asyncio
@respx.mock
async def test_process_one_article_drops_on_extraction_failure(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    article_id = await _claim(repo, run_id, qid, "https://example.com/gone", "h1")

    respx.get("https://example.com/gone").mock(return_value=httpx.Response(404))

    async with httpx.AsyncClient() as http_client:
        outcome = await process_one_article(
            repo=repo,
            http_client=http_client,
            embed_client=_FakeEmbedClient(),
            chat_graph=_fake_graph(),
            run_id=run_id,
            query_id=qid,
            query_text="q",
            query_embedding=np.array([1.0, 0.0], dtype=np.float32),
            article_id=article_id,
            url="https://example.com/gone",
            fallback_title=None,
            extraction_cfg=FAST_EXTRACTION_CFG,
            dedup_cfg=DEDUP_CFG,
            scoring_cfg=SCORING_CFG,
            models_cfg=MODELS_CFG,
        )

    assert outcome == ArticleOutcome.DROPPED
    article = await repo.get_article(article_id)
    assert article["extraction_status"] == ExtractionStatus.DROPPED.value


@pytest.mark.asyncio
@respx.mock
async def test_process_one_article_marks_duplicate_on_matching_content_hash(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)

    html = (FIXTURES / "article_ja.html").read_text(encoding="utf-8")

    # seed an already-stored article with the exact content hash trafilatura will produce for this html
    from app.extraction.extract import extract_content

    pre_extracted = await extract_content(html, "https://other-publisher.example/a")
    existing_id = await _claim(repo, run_id, qid, "https://other-publisher.example/a", "existing")
    await repo.update_extraction(existing_id, pre_extracted)

    new_article_id = await _claim(repo, run_id, qid, "https://www.nikkei.com/b", "h2")
    respx.get("https://www.nikkei.com/b").mock(return_value=httpx.Response(200, text=html))

    async with httpx.AsyncClient() as http_client:
        outcome = await process_one_article(
            repo=repo,
            http_client=http_client,
            embed_client=_FakeEmbedClient(vector=[1.0, 0.0]),
            chat_graph=_fake_graph(),
            run_id=run_id,
            query_id=qid,
            query_text="q",
            query_embedding=np.array([1.0, 0.0], dtype=np.float32),
            article_id=new_article_id,
            url="https://www.nikkei.com/b",
            fallback_title=None,
            extraction_cfg=FAST_EXTRACTION_CFG,
            dedup_cfg=DEDUP_CFG,
            scoring_cfg=SCORING_CFG,
            models_cfg=MODELS_CFG,
        )

    assert outcome == ArticleOutcome.DUPLICATE
    article = await repo.get_article(new_article_id)
    assert article["extraction_status"] == ExtractionStatus.DUPLICATE.value
    assert article["duplicate_of"] == existing_id


@pytest.mark.asyncio
@respx.mock
async def test_process_one_article_fails_gracefully_on_unexpected_embedding_error(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    article_id = await _claim(repo, run_id, qid, "https://www.nikkei.com/c", "h3")

    html = (FIXTURES / "article_ja.html").read_text(encoding="utf-8")
    respx.get("https://www.nikkei.com/c").mock(return_value=httpx.Response(200, text=html))

    async with httpx.AsyncClient() as http_client:
        outcome = await process_one_article(
            repo=repo,
            http_client=http_client,
            embed_client=_FakeEmbedClient(raise_error=True),
            chat_graph=_fake_graph(),
            run_id=run_id,
            query_id=qid,
            query_text="q",
            query_embedding=np.array([1.0, 0.0], dtype=np.float32),
            article_id=article_id,
            url="https://www.nikkei.com/c",
            fallback_title=None,
            extraction_cfg=FAST_EXTRACTION_CFG,
            dedup_cfg=DEDUP_CFG,
            scoring_cfg=SCORING_CFG,
            models_cfg=MODELS_CFG,
        )

    assert outcome == ArticleOutcome.FAILED
    article = await repo.get_article(article_id)
    assert article["extraction_status"] == ExtractionStatus.FAILED.value
    events = await repo.list_events(run_id)
    assert any(e["stage"] == "processing" and e["level"] == EventLevel.ERROR.value for e in events)
