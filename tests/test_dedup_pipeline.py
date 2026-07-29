from __future__ import annotations

import numpy as np
import pytest

from app.db.models import ArticleStub, ExtractionResult
from app.dedup.pipeline import check_duplicate
from app.embeddings.vectors import vector_to_bytes


async def _make_ok_article(repo, run_id, query_id, url_hash, content_hash, embedding=None):
    aid = await repo.claim_article(
        ArticleStub(run_id=run_id, query_id=query_id, url_canonical=url_hash, url_hash=url_hash)
    )
    await repo.update_extraction(aid, ExtractionResult(text="t", content_hash=content_hash, language="ja"))
    if embedding is not None:
        await repo.save_embedding(aid, vector_to_bytes(embedding), dim=len(embedding), model_id="text-embedding-3-small")
    return aid


@pytest.mark.asyncio
async def test_check_duplicate_returns_none_when_no_match(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    new_id = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="new", url_hash="new"))

    result = await check_duplicate(
        repo,
        query_id=qid,
        article_id=new_id,
        content_hash="unique-hash",
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        embedding_model_id="text-embedding-3-small",
        near_duplicate_threshold=0.92,
    )
    assert result.is_duplicate is False
    assert result.duplicate_of is None


@pytest.mark.asyncio
async def test_check_duplicate_finds_exact_content_hash_match(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    existing_id = await _make_ok_article(repo, run_id, qid, "u1", "shared-hash")

    new_id = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u2", url_hash="u2"))

    result = await check_duplicate(
        repo,
        query_id=qid,
        article_id=new_id,
        content_hash="shared-hash",
        embedding=np.array([1.0, 0.0], dtype=np.float32),  # deliberately not similar
        embedding_model_id="text-embedding-3-small",
        near_duplicate_threshold=0.92,
    )
    assert result.duplicate_of == existing_id
    assert result.reason == "content_hash"


@pytest.mark.asyncio
async def test_check_duplicate_finds_near_duplicate_via_embedding(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    existing_id = await _make_ok_article(
        repo, run_id, qid, "u1", "hash-1", embedding=np.array([1.0, 0.0], dtype=np.float32)
    )

    new_id = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u2", url_hash="u2"))

    result = await check_duplicate(
        repo,
        query_id=qid,
        article_id=new_id,
        content_hash="different-hash",
        embedding=np.array([0.999, 0.001], dtype=np.float32),
        embedding_model_id="text-embedding-3-small",
        near_duplicate_threshold=0.95,
    )
    assert result.duplicate_of == existing_id
    assert result.reason == "near_duplicate"
    assert result.similarity > 0.95


@pytest.mark.asyncio
async def test_check_duplicate_scoped_to_query_ignores_other_queries(repo):
    qid_a = await repo.upsert_query("query a", "JP", "ja")
    qid_b = await repo.upsert_query("query b", "HU", "hu")
    run_id = await repo.create_run(queries_total=2)

    await _make_ok_article(repo, run_id, qid_a, "u1", "shared-hash", embedding=np.array([1.0, 0.0], dtype=np.float32))

    new_id = await repo.claim_article(
        ArticleStub(run_id=run_id, query_id=qid_b, url_canonical="u2", url_hash="u2")
    )
    result = await check_duplicate(
        repo,
        query_id=qid_b,
        article_id=new_id,
        content_hash="shared-hash",  # same hash, but different query
        embedding=np.array([1.0, 0.0], dtype=np.float32),  # identical vector, but different query
        embedding_model_id="text-embedding-3-small",
        near_duplicate_threshold=0.92,
    )
    assert result.is_duplicate is False


@pytest.mark.asyncio
async def test_check_duplicate_finds_near_duplicate_from_an_earlier_run(repo):
    # The 48h recency window deliberately overlaps daily runs specifically so
    # a story reposted under a different URL a day later is still caught --
    # near-dup detection must see across runs, not just the current batch.
    qid = await repo.upsert_query("q", "JP", "ja")
    run_1 = await repo.create_run(queries_total=1)
    existing_id = await _make_ok_article(
        repo, run_1, qid, "u1", "hash-day-1", embedding=np.array([1.0, 0.0], dtype=np.float32)
    )

    run_2 = await repo.create_run(queries_total=1)
    new_id = await repo.claim_article(ArticleStub(run_id=run_2, query_id=qid, url_canonical="u2", url_hash="u2"))

    result = await check_duplicate(
        repo,
        query_id=qid,
        article_id=new_id,
        content_hash="hash-day-2",
        embedding=np.array([0.999, 0.001], dtype=np.float32),
        embedding_model_id="text-embedding-3-small",
        near_duplicate_threshold=0.95,
    )
    assert result.duplicate_of == existing_id
    assert result.reason == "near_duplicate"
