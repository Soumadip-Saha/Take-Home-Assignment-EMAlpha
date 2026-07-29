from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx

from app.config.settings import (
    DedupConfig,
    DiscoveryConfig,
    ExtractionConfig,
    ModelsConfig,
    PipelineConfig,
    QueryConfig,
    RelevanceWeights,
    RuntimeConfig,
    ScoringConfig,
)
from app.db.models import ArticleStub, RunStatus
from app.discovery.canonicalize import canonicalize_url, hash_url
from app.discovery.rss import build_feed_url
from app.extraction.extract import extract_content
from app.scoring.graph import ArticleAssessment, build_scoring_graph
from app.worker.pipeline import process_query, run_pipeline
from app.discovery.rate_limit import RateLimiter

FIXTURES = Path(__file__).parent / "fixtures"
FEED_FIXTURE = (FIXTURES / "google_news_sample.xml").read_bytes()
ARTICLE_HTML = (FIXTURES / "article_ja.html").read_text(encoding="utf-8")


class _FakeEmbeddingsAPI:
    async def create(self, model: str, input: str):  # noqa: A002
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0])])


class _FakeEmbedClient:
    def __init__(self) -> None:
        self.embeddings = _FakeEmbeddingsAPI()


class _FakeStructuredRunnable:
    async def ainvoke(self, messages):
        return ArticleAssessment(relevance=0.9, sentiment=0.4, reasoning="on topic")


class _FakeChatModel:
    def with_structured_output(self, schema):
        return _FakeStructuredRunnable()


def _pipeline_cfg(queries: list[QueryConfig], max_articles: int = 20) -> PipelineConfig:
    return PipelineConfig(
        queries=queries,
        discovery=DiscoveryConfig(max_articles_per_query=max_articles, recency_hours=48, rate_limit_per_sec=0),
        extraction=ExtractionConfig(max_retries=2, backoff_base_sec=0.01, timeout_sec=5.0, min_text_chars=250),
        dedup=DedupConfig(near_duplicate_threshold=0.92),
        scoring=ScoringConfig(
            relevance_weights=RelevanceWeights(cosine=0.35, llm=0.65),
            relevance_min_store=0.0,
            sentiment_neutral_band=0.15,
        ),
        models=ModelsConfig(chat="gpt-4o-mini", embedding="text-embedding-3-small", validate_on_startup=False),
        runtime=RuntimeConfig(max_concurrent_articles=4),
    )


def _mock_successful_discovery_and_extraction(query_cfg: QueryConfig, discovery_cfg: DiscoveryConfig) -> None:
    feed_url = build_feed_url(query_cfg, discovery_cfg)
    respx.get(feed_url).mock(return_value=httpx.Response(200, content=FEED_FIXTURE))
    respx.get(url__regex=r"https://news\.google\.com/rss/articles/.*").mock(
        return_value=httpx.Response(301, headers={"Location": "https://www.nikkei.com/real-article/"})
    )
    # Two distinct requests hit the publisher: resolve_google_news_url's own
    # follow_redirects=True auto-follows the 301 to the with-slash URL; then
    # extraction separately fetches the *canonicalized* (slash-stripped) URL.
    respx.get("https://www.nikkei.com/real-article/").mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    respx.get("https://www.nikkei.com/real-article").mock(return_value=httpx.Response(200, text=ARTICLE_HTML))


@pytest.mark.asyncio
@respx.mock
async def test_process_query_end_to_end_stores_articles(repo):
    query_cfg = QueryConfig(query="日本銀行 金融政策", country="JP", language="ja")
    cfg = _pipeline_cfg([query_cfg])
    _mock_successful_discovery_and_extraction(query_cfg, cfg.discovery)

    run_id = await repo.create_run(queries_total=1)
    async with httpx.AsyncClient() as http_client:
        counters = await process_query(
            repo=repo,
            http_client=http_client,
            embed_client=_FakeEmbedClient(),
            chat_graph=build_scoring_graph(_FakeChatModel()),
            discovery_limiter=RateLimiter(rate_per_sec=0),
            run_id=run_id,
            query_cfg=query_cfg,
            pipeline_cfg=cfg,
        )

    # the fixture has 2 feed items that both redirect to the SAME publisher URL,
    # so the second one is caught as an exact URL duplicate at claim time.
    assert counters.discovered == 2
    assert counters.stored == 1
    assert counters.duplicate == 1
    assert counters.dropped == 0


@pytest.mark.asyncio
@respx.mock
async def test_process_query_returns_early_when_all_items_are_exact_duplicates(repo):
    query_cfg = QueryConfig(query="日本銀行 金融政策", country="JP", language="ja")
    cfg = _pipeline_cfg([query_cfg])
    _mock_successful_discovery_and_extraction(query_cfg, cfg.discovery)

    # Both feed items resolve to this same canonical URL; claim it up front
    # so process_query sees zero unclaimed items and takes the early-return
    # path (never computes a query embedding or starts the queue).
    qid = await repo.upsert_query(query_cfg.query, query_cfg.country, query_cfg.language)
    seed_run = await repo.create_run(queries_total=1)
    canonical = canonicalize_url("https://www.nikkei.com/real-article/")
    await repo.claim_article(
        ArticleStub(run_id=seed_run, query_id=qid, url_canonical=canonical, url_hash=hash_url(canonical))
    )

    run_id = await repo.create_run(queries_total=1)
    async with httpx.AsyncClient() as http_client:
        counters = await process_query(
            repo=repo,
            http_client=http_client,
            embed_client=_FakeEmbedClient(),
            chat_graph=build_scoring_graph(_FakeChatModel()),
            discovery_limiter=RateLimiter(rate_per_sec=0),
            run_id=run_id,
            query_cfg=query_cfg,
            pipeline_cfg=cfg,
        )

    assert counters.discovered == 2
    assert counters.duplicate == 2
    assert counters.stored == 0
    assert counters.dropped == 0


@pytest.mark.asyncio
@respx.mock
async def test_process_query_dispatches_duplicate_and_dropped_outcomes(repo):
    query_cfg = QueryConfig(query="q", country="JP", language="ja")
    cfg = _pipeline_cfg([query_cfg])
    feed_url = build_feed_url(query_cfg, cfg.discovery)

    two_item_feed = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
<item><title>Duplicate story</title><link>https://news.google.com/rss/articles/CBMiDUP?oc=5</link></item>
<item><title>Broken link</title><link>https://news.google.com/rss/articles/CBMiFAIL?oc=5</link></item>
</channel></rss>
"""
    respx.get(feed_url).mock(return_value=httpx.Response(200, content=two_item_feed))
    respx.get("https://news.google.com/rss/articles/CBMiDUP?oc=5").mock(
        return_value=httpx.Response(301, headers={"Location": "https://example.com/dup"})
    )
    respx.get("https://news.google.com/rss/articles/CBMiFAIL?oc=5").mock(
        return_value=httpx.Response(301, headers={"Location": "https://example.com/fail"})
    )
    respx.get("https://example.com/dup").mock(return_value=httpx.Response(200, text=ARTICLE_HTML))
    respx.get("https://example.com/fail").mock(return_value=httpx.Response(404))

    # Pre-seed an already-stored article with the exact content hash the
    # "dup" item's extraction will produce -- deterministic, no race with a
    # concurrently-processed near-duplicate.
    qid = await repo.upsert_query(query_cfg.query, query_cfg.country, query_cfg.language)
    seed_run = await repo.create_run(queries_total=1)
    pre_extracted = await extract_content(ARTICLE_HTML, "https://example.com/pre-existing")
    existing_id = await repo.claim_article(
        ArticleStub(run_id=seed_run, query_id=qid, url_canonical="https://example.com/pre-existing", url_hash="preexisting")
    )
    await repo.update_extraction(existing_id, pre_extracted)

    run_id = await repo.create_run(queries_total=1)
    async with httpx.AsyncClient() as http_client:
        counters = await process_query(
            repo=repo,
            http_client=http_client,
            embed_client=_FakeEmbedClient(),
            chat_graph=build_scoring_graph(_FakeChatModel()),
            discovery_limiter=RateLimiter(rate_per_sec=0),
            run_id=run_id,
            query_cfg=query_cfg,
            pipeline_cfg=cfg,
        )

    assert counters.discovered == 2
    assert counters.duplicate == 1
    assert counters.dropped == 1
    assert counters.stored == 0


@pytest.mark.asyncio
@respx.mock
async def test_run_pipeline_completes_when_all_queries_succeed(repo):
    query_cfg = QueryConfig(query="日本銀行 金融政策", country="JP", language="ja")
    cfg = _pipeline_cfg([query_cfg])
    _mock_successful_discovery_and_extraction(query_cfg, cfg.discovery)

    summary = await run_pipeline(
        repo=repo,
        http_client=httpx.AsyncClient(),
        embed_client=_FakeEmbedClient(),
        chat_graph=build_scoring_graph(_FakeChatModel()),
        pipeline_cfg=cfg,
    )

    assert summary.status == RunStatus.COMPLETED
    assert summary.queries_failed == 0
    assert summary.counters.stored == 1
    run_row = await repo.get_run(summary.run_id)
    assert run_row["status"] == RunStatus.COMPLETED.value
    assert run_row["finished_at"] is not None


@pytest.mark.asyncio
@respx.mock
async def test_run_pipeline_isolates_a_failing_query_but_still_completes(repo):
    good_query = QueryConfig(query="日本銀行 金融政策", country="JP", language="ja")
    bad_query = QueryConfig(query="broken query", country="HU", language="hu")
    cfg = _pipeline_cfg([good_query, bad_query])

    _mock_successful_discovery_and_extraction(good_query, cfg.discovery)
    bad_feed_url = build_feed_url(bad_query, cfg.discovery)
    respx.get(bad_feed_url).mock(return_value=httpx.Response(500))

    summary = await run_pipeline(
        repo=repo,
        http_client=httpx.AsyncClient(),
        embed_client=_FakeEmbedClient(),
        chat_graph=build_scoring_graph(_FakeChatModel()),
        pipeline_cfg=cfg,
    )

    assert summary.status == RunStatus.COMPLETED  # partial success -> still completed
    assert summary.queries_failed == 1
    assert summary.counters.stored == 1  # the good query's article still got through
    run_row = await repo.get_run(summary.run_id)
    assert "1/2 queries failed" in run_row["error_message"]


@pytest.mark.asyncio
@respx.mock
async def test_run_pipeline_marks_failed_when_every_query_fails(repo):
    bad_query = QueryConfig(query="broken query", country="HU", language="hu")
    cfg = _pipeline_cfg([bad_query])
    bad_feed_url = build_feed_url(bad_query, cfg.discovery)
    respx.get(bad_feed_url).mock(return_value=httpx.Response(500))

    summary = await run_pipeline(
        repo=repo,
        http_client=httpx.AsyncClient(),
        embed_client=_FakeEmbedClient(),
        chat_graph=build_scoring_graph(_FakeChatModel()),
        pipeline_cfg=cfg,
    )

    assert summary.status == RunStatus.FAILED
    assert summary.queries_failed == 1


@pytest.mark.asyncio
@respx.mock
async def test_run_pipeline_skips_disabled_queries(repo):
    enabled = QueryConfig(query="日本銀行 金融政策", country="JP", language="ja", enabled=True)
    disabled = QueryConfig(query="ignored query", country="HU", language="hu", enabled=False)
    cfg = _pipeline_cfg([enabled, disabled])
    _mock_successful_discovery_and_extraction(enabled, cfg.discovery)

    summary = await run_pipeline(
        repo=repo,
        http_client=httpx.AsyncClient(),
        embed_client=_FakeEmbedClient(),
        chat_graph=build_scoring_graph(_FakeChatModel()),
        pipeline_cfg=cfg,
    )

    assert summary.queries_total == 1
    assert summary.status == RunStatus.COMPLETED
