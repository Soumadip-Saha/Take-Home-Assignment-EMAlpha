from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from app.db.models import (
    ArticleStub,
    EventLevel,
    ExtractionResult,
    ExtractionStatus,
    RunStatus,
    ScoreResult,
    SentimentLabel,
)


@pytest.mark.asyncio
async def test_upsert_query_is_idempotent(repo):
    qid1 = await repo.upsert_query("日本銀行 金融政策", "JP", "ja")
    qid2 = await repo.upsert_query("日本銀行 金融政策", "JP", "ja")
    assert qid1 == qid2

    other = await repo.upsert_query("Magyar Nemzeti Bank", "HU", "hu")
    assert other != qid1


@pytest.mark.asyncio
async def test_run_lifecycle_tracks_counters(repo):
    run_id = await repo.create_run(queries_total=2)
    run = await repo.get_run(run_id)
    assert run["status"] == RunStatus.RUNNING.value
    assert run["finished_at"] is None

    await repo.finish_run(run_id, RunStatus.COMPLETED, discovered=5, stored=3, dropped=1, duplicate=1)
    run = await repo.get_run(run_id)
    assert run["status"] == RunStatus.COMPLETED.value
    assert run["finished_at"] is not None
    assert (run["articles_discovered"], run["articles_stored"], run["articles_dropped"], run["articles_duplicate"]) == (
        5,
        3,
        1,
        1,
    )


@pytest.mark.asyncio
async def test_claim_article_rejects_exact_duplicate_url(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    stub = ArticleStub(run_id=run_id, query_id=qid, url_canonical="https://example.com/a", url_hash="h1")

    first = await repo.claim_article(stub)
    assert first is not None

    duplicate = await repo.claim_article(stub)
    assert duplicate is None, "same (query_id, url_hash) must be rejected as an exact duplicate"

    # A second run against the same query should still see it as a duplicate
    # -- exact dedup is scoped to the query, not the run, so the 48h
    # recency-window overlap doesn't create repeat rows across daily runs.
    run_id_2 = await repo.create_run(queries_total=1)
    stub2 = ArticleStub(run_id=run_id_2, query_id=qid, url_canonical="https://example.com/a", url_hash="h1")
    assert await repo.claim_article(stub2) is None


@pytest.mark.asyncio
async def test_claim_article_reraises_foreign_key_violations_instead_of_swallowing_them(repo):
    # A bad run_id/query_id is a caller bug, not a duplicate URL -- must not
    # be silently swallowed as if it were a legitimate duplicate-URL claim.
    stub = ArticleStub(run_id=999999, query_id=999999, url_canonical="u", url_hash="h")
    with pytest.raises(sqlite3.IntegrityError):
        await repo.claim_article(stub)


@pytest.mark.asyncio
async def test_claim_article_allows_same_url_hash_across_different_queries(repo):
    qid_a = await repo.upsert_query("query a", "JP", "ja")
    qid_b = await repo.upsert_query("query b", "HU", "hu")
    run_id = await repo.create_run(queries_total=2)

    a = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid_a, url_canonical="u", url_hash="same"))
    b = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid_b, url_canonical="u", url_hash="same"))
    assert a is not None and b is not None and a != b


@pytest.mark.asyncio
async def test_update_extraction_sets_text_and_preserves_existing_fields_on_null(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    aid = await repo.claim_article(
        ArticleStub(run_id=run_id, query_id=qid, url_canonical="u", url_hash="h", title="original title")
    )

    await repo.update_extraction(
        aid, ExtractionResult(text="body text", content_hash="c1", language="ja", title=None)
    )
    article = await repo.get_article(aid)
    assert article["text"] == "body text"
    assert article["title"] == "original title", "COALESCE should keep the stub title when extraction has none"
    assert article["extraction_status"] == ExtractionStatus.OK.value


@pytest.mark.asyncio
async def test_mark_status_dropped_and_duplicate(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    a1 = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u1", url_hash="h1"))
    a2 = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u2", url_hash="h2"))

    await repo.mark_status(a1, ExtractionStatus.DROPPED)
    article = await repo.get_article(a1)
    assert article["extraction_status"] == ExtractionStatus.DROPPED.value

    await repo.mark_status(a2, ExtractionStatus.DUPLICATE, duplicate_of=a1)
    article = await repo.get_article(a2)
    assert article["extraction_status"] == ExtractionStatus.DUPLICATE.value
    assert article["duplicate_of"] == a1


@pytest.mark.asyncio
async def test_content_hash_lookup_excludes_self_and_non_ok_articles(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    a1 = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u1", url_hash="h1"))
    await repo.update_extraction(a1, ExtractionResult(text="t", content_hash="same-hash", language="ja"))

    a2 = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u2", url_hash="h2"))

    found = await repo.find_by_content_hash(qid, "same-hash", exclude_article_id=a2)
    assert found == a1

    # a1 itself must never match against its own content hash
    assert await repo.find_by_content_hash(qid, "same-hash", exclude_article_id=a1) is None


@pytest.mark.asyncio
async def test_embedding_roundtrip_preserves_bytes_and_dim(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    aid = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u", url_hash="h"))
    await repo.update_extraction(aid, ExtractionResult(text="t", content_hash="c", language="ja"))

    vec = np.random.default_rng(0).random(1536).astype("float32")
    await repo.save_embedding(aid, vec.tobytes(), dim=1536, model_id="text-embedding-3-small")

    rows = await repo.get_query_embeddings(qid, model_id="text-embedding-3-small")
    assert len(rows) == 1
    got_article_id, got_bytes, got_dim = rows[0]
    assert got_article_id == aid
    assert got_dim == 1536
    assert np.frombuffer(got_bytes, dtype="float32").tolist() == vec.tolist()


@pytest.mark.asyncio
async def test_get_query_embeddings_spans_multiple_runs(repo):
    # The 48h recency window deliberately overlaps daily runs, so near-dup
    # detection must see embeddings from earlier runs of the same query, not
    # just the current run's batch.
    qid = await repo.upsert_query("q", "JP", "ja")
    run_1 = await repo.create_run(queries_total=1)
    a1 = await repo.claim_article(ArticleStub(run_id=run_1, query_id=qid, url_canonical="u1", url_hash="h1"))
    await repo.update_extraction(a1, ExtractionResult(text="t", content_hash="c1", language="ja"))
    await repo.save_embedding(a1, b"\x00" * (4 * 8), dim=8, model_id="m")

    run_2 = await repo.create_run(queries_total=1)
    a2 = await repo.claim_article(ArticleStub(run_id=run_2, query_id=qid, url_canonical="u2", url_hash="h2"))
    await repo.update_extraction(a2, ExtractionResult(text="t", content_hash="c2", language="ja"))
    await repo.save_embedding(a2, b"\x00" * (4 * 8), dim=8, model_id="m")

    rows = await repo.get_query_embeddings(qid, model_id="m")
    assert {r[0] for r in rows} == {a1, a2}


@pytest.mark.asyncio
async def test_get_query_embeddings_excludes_other_embedding_models(repo):
    # If the configured embedding model ever changes, older vectors may have
    # a different dimensionality -- comparing across models would crash
    # cosine_similarity, so the pool must be scoped to the current model.
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    a1 = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u1", url_hash="h1"))
    await repo.update_extraction(a1, ExtractionResult(text="t", content_hash="c1", language="ja"))
    await repo.save_embedding(a1, b"\x00" * (4 * 8), dim=8, model_id="text-embedding-3-small")

    a2 = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u2", url_hash="h2"))
    await repo.update_extraction(a2, ExtractionResult(text="t", content_hash="c2", language="ja"))
    await repo.save_embedding(a2, b"\x00" * (4 * 16), dim=16, model_id="text-embedding-3-large")

    rows = await repo.get_query_embeddings(qid, model_id="text-embedding-3-small")
    assert {r[0] for r in rows} == {a1}


@pytest.mark.asyncio
async def test_save_scores_upserts_on_conflict(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    aid = await repo.claim_article(ArticleStub(run_id=run_id, query_id=qid, url_canonical="u", url_hash="h"))
    await repo.update_extraction(aid, ExtractionResult(text="t", content_hash="c", language="ja"))

    score = ScoreResult(
        relevance_cosine=0.5,
        relevance_llm=0.6,
        relevance_final=0.57,
        sentiment_llm=-0.2,
        sentiment_final=-0.1,
        label=SentimentLabel.NEGATIVE,
        model_chat="gpt-4o-mini",
        model_embedding="text-embedding-3-small",
    )
    await repo.save_scores(aid, score)

    updated = ScoreResult(
        relevance_cosine=0.9,
        relevance_llm=0.95,
        relevance_final=0.93,
        sentiment_llm=0.4,
        sentiment_final=0.3,
        label=SentimentLabel.POSITIVE,
        model_chat="gpt-4o-mini",
        model_embedding="text-embedding-3-small",
    )
    await repo.save_scores(aid, updated)

    rows = await repo.list_articles(query_id=qid)
    assert len(rows) == 1
    assert rows[0]["label"] == SentimentLabel.POSITIVE.value
    assert rows[0]["relevance_final"] == pytest.approx(0.93)


@pytest.mark.asyncio
async def test_list_articles_filters_by_language_label_and_min_relevance(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)

    async def make(url_hash, language, relevance, label):
        aid = await repo.claim_article(
            ArticleStub(run_id=run_id, query_id=qid, url_canonical=url_hash, url_hash=url_hash)
        )
        await repo.update_extraction(aid, ExtractionResult(text="t", content_hash=url_hash, language=language))
        await repo.save_scores(
            aid,
            ScoreResult(
                relevance_cosine=relevance,
                relevance_llm=relevance,
                relevance_final=relevance,
                sentiment_llm=0.0,
                sentiment_final=0.0,
                label=label,
                model_chat="gpt-4o-mini",
                model_embedding="text-embedding-3-small",
            ),
        )
        return aid

    await make("a", "ja", 0.9, SentimentLabel.POSITIVE)
    await make("b", "ja", 0.2, SentimentLabel.NEGATIVE)
    await make("c", "hu", 0.8, SentimentLabel.NEUTRAL)

    assert len(await repo.list_articles(query_id=qid, language="ja")) == 2
    assert len(await repo.list_articles(query_id=qid, min_relevance=0.5)) == 2
    assert len(await repo.list_articles(query_id=qid, label=SentimentLabel.NEGATIVE.value)) == 1

    # extraction_status != 'ok' rows (e.g. pending/dropped) must never surface via the API path
    pending = await repo.claim_article(
        ArticleStub(run_id=run_id, query_id=qid, url_canonical="d", url_hash="d")
    )
    all_rows = await repo.list_articles(query_id=qid)
    assert all(r["id"] != pending for r in all_rows)


@pytest.mark.asyncio
async def test_events_are_recorded_and_scoped_to_run(repo):
    qid = await repo.upsert_query("q", "JP", "ja")
    run_id = await repo.create_run(queries_total=1)
    other_run_id = await repo.create_run(queries_total=1)

    await repo.log_event(
        "discovery", EventLevel.INFO, "found 3 articles", run_id=run_id, query_id=qid, payload={"n": 3}
    )
    await repo.log_event("discovery", EventLevel.WARNING, "unrelated run", run_id=other_run_id, query_id=qid)

    events = await repo.list_events(run_id)
    assert len(events) == 1
    assert events[0]["message"] == "found 3 articles"
    assert events[0]["level"] == EventLevel.INFO.value


@pytest.mark.asyncio
async def test_wal_mode_is_enabled(repo):
    cur = await repo._conn.execute("PRAGMA journal_mode")
    row = await cur.fetchone()
    assert row[0].lower() == "wal"
