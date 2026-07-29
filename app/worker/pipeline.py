"""Per-query and per-run orchestration: discovery -> exact-URL-dedup claim
(the DB UNIQUE constraint) -> bounded concurrent article processing ->
counters. A query-level failure (e.g. discovery totally unreachable) is
caught here and does not abort the other queries in the run (plan.md's
reliability requirement extends from articles up to queries).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx
import numpy as np
from langgraph.graph.state import CompiledStateGraph
from openai import AsyncOpenAI

from app.config.settings import PipelineConfig, QueryConfig
from app.db.models import ArticleStub, EventLevel, RunStatus
from app.db.repository import Repository
from app.discovery.pipeline import discover_query
from app.discovery.rate_limit import RateLimiter
from app.embeddings.client import embed_text
from app.worker.article_processor import ArticleOutcome, process_one_article
from app.worker.queue import run_bounded

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RunCounters:
    discovered: int = 0
    stored: int = 0
    dropped: int = 0
    duplicate: int = 0

    def add(self, other: "RunCounters") -> None:
        self.discovered += other.discovered
        self.stored += other.stored
        self.dropped += other.dropped
        self.duplicate += other.duplicate


@dataclass(slots=True)
class RunSummary:
    run_id: int
    status: RunStatus
    counters: RunCounters
    queries_total: int
    queries_failed: int


async def process_query(
    *,
    repo: Repository,
    http_client: httpx.AsyncClient,
    embed_client: AsyncOpenAI,
    chat_graph: CompiledStateGraph,
    discovery_limiter: RateLimiter,
    run_id: int,
    query_cfg: QueryConfig,
    pipeline_cfg: PipelineConfig,
) -> RunCounters:
    query_id = await repo.upsert_query(query_cfg.query, query_cfg.country, query_cfg.language)
    await repo.log_event("discovery", EventLevel.INFO, "discovery started", run_id=run_id, query_id=query_id)

    discovered = await discover_query(http_client, query_cfg, pipeline_cfg.discovery, discovery_limiter)
    await repo.log_event(
        "discovery",
        EventLevel.INFO,
        f"discovered {len(discovered)} candidate articles",
        run_id=run_id,
        query_id=query_id,
        payload={"count": len(discovered)},
    )

    counters = RunCounters(discovered=len(discovered))

    claimed: list[tuple[int, str, str | None]] = []  # (article_id, url, fallback title)
    for item in discovered:
        stub = ArticleStub(
            run_id=run_id,
            query_id=query_id,
            url_canonical=item.url_canonical,
            url_hash=item.url_hash,
            title=item.title,
            publisher=item.publisher,
            published_at=item.published_at,
        )
        article_id = await repo.claim_article(stub)
        if article_id is None:
            counters.duplicate += 1
            await repo.log_event(
                "dedup",
                EventLevel.INFO,
                "exact URL duplicate (already claimed this run or an earlier one)",
                run_id=run_id,
                query_id=query_id,
                payload={"url": item.url_canonical},
            )
            continue
        claimed.append((article_id, item.url_canonical, item.title))

    if not claimed:
        return counters

    query_vector = np.asarray(
        await embed_text(embed_client, query_cfg.query, model=pipeline_cfg.models.embedding), dtype=np.float32
    )

    async def handle(item: tuple[int, str, str | None]) -> None:
        article_id, url, title = item
        outcome = await process_one_article(
            repo=repo,
            http_client=http_client,
            embed_client=embed_client,
            chat_graph=chat_graph,
            run_id=run_id,
            query_id=query_id,
            query_text=query_cfg.query,
            query_embedding=query_vector,
            article_id=article_id,
            url=url,
            fallback_title=title,
            extraction_cfg=pipeline_cfg.extraction,
            dedup_cfg=pipeline_cfg.dedup,
            scoring_cfg=pipeline_cfg.scoring,
            models_cfg=pipeline_cfg.models,
        )
        if outcome == ArticleOutcome.STORED:
            counters.stored += 1
        elif outcome == ArticleOutcome.DUPLICATE:
            counters.duplicate += 1
        else:
            counters.dropped += 1

    await run_bounded(claimed, pipeline_cfg.runtime.max_concurrent_articles, handle)
    return counters


async def run_pipeline(
    *,
    repo: Repository,
    http_client: httpx.AsyncClient,
    embed_client: AsyncOpenAI,
    chat_graph: CompiledStateGraph,
    pipeline_cfg: PipelineConfig,
) -> RunSummary:
    enabled_queries = [q for q in pipeline_cfg.queries if q.enabled]
    run_id = await repo.create_run(queries_total=len(enabled_queries))
    await repo.log_event(
        "run", EventLevel.INFO, "run started", run_id=run_id, payload={"queries": len(enabled_queries)}
    )

    discovery_limiter = RateLimiter(rate_per_sec=pipeline_cfg.discovery.rate_limit_per_sec)

    total = RunCounters()
    queries_failed = 0
    for query_cfg in enabled_queries:
        try:
            counters = await process_query(
                repo=repo,
                http_client=http_client,
                embed_client=embed_client,
                chat_graph=chat_graph,
                discovery_limiter=discovery_limiter,
                run_id=run_id,
                query_cfg=query_cfg,
                pipeline_cfg=pipeline_cfg,
            )
            total.add(counters)
        except Exception as exc:
            queries_failed += 1
            logger.exception("query processing failed", extra={"run_id": run_id, "query": query_cfg.query})
            await repo.log_event("run", EventLevel.ERROR, f"query '{query_cfg.query}' failed: {exc}", run_id=run_id)

    status = RunStatus.FAILED if enabled_queries and queries_failed == len(enabled_queries) else RunStatus.COMPLETED
    error_message = f"{queries_failed}/{len(enabled_queries)} queries failed" if queries_failed else None
    await repo.finish_run(
        run_id,
        status,
        discovered=total.discovered,
        stored=total.stored,
        dropped=total.dropped,
        duplicate=total.duplicate,
        error_message=error_message,
    )
    await repo.log_event(
        "run",
        EventLevel.INFO,
        f"run finished: {status.value}",
        run_id=run_id,
        payload={
            "discovered": total.discovered,
            "stored": total.stored,
            "dropped": total.dropped,
            "duplicate": total.duplicate,
        },
    )

    return RunSummary(
        run_id=run_id,
        status=status,
        counters=total,
        queries_total=len(enabled_queries),
        queries_failed=queries_failed,
    )
