"""Per-article business logic: extract -> embed -> dedup -> score -> persist
(plan.md §2, steps 4-9). One try/except wraps the whole thing -- any failure
at any step, expected or not, always leaves the article's DB row in a
correct terminal state and never propagates to abort the rest of the batch.
"""
from __future__ import annotations

import logging
from enum import StrEnum

import httpx
import numpy as np
from langgraph.graph.state import CompiledStateGraph
from openai import AsyncOpenAI

from app.config.settings import DedupConfig, ExtractionConfig, ModelsConfig, ScoringConfig
from app.db.models import EventLevel, ExtractionStatus
from app.db.repository import Repository
from app.dedup.pipeline import check_duplicate
from app.embeddings.client import embed_text
from app.embeddings.vectors import vector_to_bytes
from app.extraction.pipeline import ExtractionOutcome, extract_article
from app.scoring.pipeline import score_article

logger = logging.getLogger(__name__)


class ArticleOutcome(StrEnum):
    STORED = "stored"
    DROPPED = "dropped"
    DUPLICATE = "duplicate"
    FAILED = "failed"


async def process_one_article(
    *,
    repo: Repository,
    http_client: httpx.AsyncClient,
    embed_client: AsyncOpenAI,
    chat_graph: CompiledStateGraph,
    run_id: int,
    query_id: int,
    query_text: str,
    query_embedding: np.ndarray,
    article_id: int,
    url: str,
    fallback_title: str | None,
    extraction_cfg: ExtractionConfig,
    dedup_cfg: DedupConfig,
    scoring_cfg: ScoringConfig,
    models_cfg: ModelsConfig,
) -> ArticleOutcome:
    try:
        attempt = await extract_article(http_client, url, extraction_cfg)
        if attempt.outcome != ExtractionOutcome.OK:
            await repo.mark_status(article_id, ExtractionStatus.DROPPED)
            await repo.log_event(
                "extraction",
                EventLevel.WARNING,
                f"dropped: {attempt.outcome.value}",
                run_id=run_id,
                query_id=query_id,
                article_id=article_id,
                payload={"error": attempt.error, "url": url},
            )
            return ArticleOutcome.DROPPED

        result = attempt.result
        assert result is not None
        await repo.update_extraction(article_id, result)

        raw_vector = await embed_text(embed_client, result.text, model=models_cfg.embedding)
        article_vector = np.asarray(raw_vector, dtype=np.float32)
        await repo.save_embedding(
            article_id, vector_to_bytes(article_vector), dim=article_vector.shape[0], model_id=models_cfg.embedding
        )

        dedup_result = await check_duplicate(
            repo,
            query_id=query_id,
            article_id=article_id,
            content_hash=result.content_hash,
            embedding=article_vector,
            embedding_model_id=models_cfg.embedding,
            near_duplicate_threshold=dedup_cfg.near_duplicate_threshold,
        )
        if dedup_result.is_duplicate:
            await repo.mark_status(article_id, ExtractionStatus.DUPLICATE, duplicate_of=dedup_result.duplicate_of)
            await repo.log_event(
                "dedup",
                EventLevel.INFO,
                f"duplicate via {dedup_result.reason}",
                run_id=run_id,
                query_id=query_id,
                article_id=article_id,
                payload={"duplicate_of": dedup_result.duplicate_of, "similarity": dedup_result.similarity},
            )
            return ArticleOutcome.DUPLICATE

        title = result.title or fallback_title or ""
        score = await score_article(
            chat_graph,
            query=query_text,
            query_embedding=query_embedding,
            article_title=title,
            article_text=result.text,
            article_embedding=article_vector,
            relevance_weights=scoring_cfg.relevance_weights,
            sentiment_neutral_band=scoring_cfg.sentiment_neutral_band,
            model_chat=models_cfg.chat,
            model_embedding=models_cfg.embedding,
        )
        await repo.save_scores(article_id, score)
        return ArticleOutcome.STORED

    except Exception as exc:
        logger.exception(
            "article processing failed", extra={"article_id": article_id, "run_id": run_id, "query_id": query_id}
        )
        await repo.mark_status(article_id, ExtractionStatus.FAILED)
        await repo.log_event(
            "processing",
            EventLevel.ERROR,
            f"unexpected error: {exc}",
            run_id=run_id,
            query_id=query_id,
            article_id=article_id,
        )
        return ArticleOutcome.FAILED
