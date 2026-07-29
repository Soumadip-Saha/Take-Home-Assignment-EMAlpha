"""All SQL lives here. Pipeline stages and the API talk to this class, never
to aiosqlite directly, so the schema can change without touching call sites.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

import aiosqlite

from app.db.models import ArticleStub, EventLevel, ExtractionResult, ExtractionStatus, RunStatus, ScoreResult
from app.util import utcnow_iso


class Repository:
    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn

    # -- queries ----------------------------------------------------------

    async def upsert_query(self, query: str, country: str, language: str) -> int:
        await self._conn.execute(
            "INSERT INTO queries (query, country, language, enabled, created_at) VALUES (?, ?, ?, 1, ?) "
            "ON CONFLICT(query, country, language) DO NOTHING",
            (query, country, language, utcnow_iso()),
        )
        await self._conn.commit()
        cur = await self._conn.execute(
            "SELECT id FROM queries WHERE query = ? AND country = ? AND language = ?",
            (query, country, language),
        )
        row = await cur.fetchone()
        assert row is not None
        return row["id"]

    async def list_queries(self) -> list[aiosqlite.Row]:
        cur = await self._conn.execute("SELECT * FROM queries ORDER BY id ASC")
        return list(await cur.fetchall())

    # -- runs ---------------------------------------------------------------

    async def create_run(self, queries_total: int) -> int:
        cur = await self._conn.execute(
            "INSERT INTO runs (started_at, status, queries_total) VALUES (?, ?, ?)",
            (utcnow_iso(), RunStatus.RUNNING.value, queries_total),
        )
        await self._conn.commit()
        assert cur.lastrowid is not None
        return cur.lastrowid

    async def finish_run(
        self,
        run_id: int,
        status: RunStatus,
        *,
        discovered: int = 0,
        stored: int = 0,
        dropped: int = 0,
        duplicate: int = 0,
        error_message: str | None = None,
    ) -> None:
        await self._conn.execute(
            "UPDATE runs SET finished_at=?, status=?, articles_discovered=?, articles_stored=?, "
            "articles_dropped=?, articles_duplicate=?, error_message=? WHERE id=?",
            (utcnow_iso(), status.value, discovered, stored, dropped, duplicate, error_message, run_id),
        )
        await self._conn.commit()

    async def get_run(self, run_id: int) -> aiosqlite.Row | None:
        cur = await self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,))
        return await cur.fetchone()

    async def list_runs(self, limit: int = 20) -> list[aiosqlite.Row]:
        cur = await self._conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))
        return list(await cur.fetchall())

    # -- articles -------------------------------------------------------------

    async def claim_article(self, stub: ArticleStub) -> int | None:
        """Insert a stub row claiming (query_id, url_hash).

        Returns the new article id, or None if that URL is already known for
        this query (this run or a prior one) -- the DB's UNIQUE constraint is
        the exact-duplicate check, so callers don't need a pre-fetch lookup.
        """
        try:
            cur = await self._conn.execute(
                "INSERT INTO articles (run_id, query_id, url_canonical, url_hash, title, publisher, "
                "published_at, extraction_status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    stub.run_id,
                    stub.query_id,
                    stub.url_canonical,
                    stub.url_hash,
                    stub.title,
                    stub.publisher,
                    stub.published_at,
                    ExtractionStatus.PENDING.value,
                    utcnow_iso(),
                ),
            )
            await self._conn.commit()
            assert cur.lastrowid is not None
            return cur.lastrowid
        except sqlite3.IntegrityError as exc:
            await self._conn.rollback()
            if getattr(exc, "sqlite_errorname", None) != "SQLITE_CONSTRAINT_UNIQUE":
                # A FK violation (bad run_id/query_id) is a caller bug, not a
                # duplicate URL -- swallowing it here would hide the bug and
                # silently miscount duplicates. Checked via sqlite's structured
                # error code rather than matching the message text, which isn't
                # guaranteed stable across SQLite versions/builds.
                raise
            return None

    async def find_by_content_hash(self, query_id: int, content_hash: str, exclude_article_id: int) -> int | None:
        cur = await self._conn.execute(
            "SELECT id FROM articles WHERE query_id = ? AND content_hash = ? AND extraction_status = ? "
            "AND id != ? ORDER BY id ASC LIMIT 1",
            (query_id, content_hash, ExtractionStatus.OK.value, exclude_article_id),
        )
        row = await cur.fetchone()
        return row["id"] if row else None

    async def update_extraction(self, article_id: int, result: ExtractionResult) -> None:
        await self._conn.execute(
            "UPDATE articles SET text=?, content_hash=?, language=?, title=COALESCE(?, title), "
            "publisher=COALESCE(?, publisher), published_at=COALESCE(?, published_at), extraction_status=? "
            "WHERE id=?",
            (
                result.text,
                result.content_hash,
                result.language,
                result.title,
                result.publisher,
                result.published_at,
                ExtractionStatus.OK.value,
                article_id,
            ),
        )
        await self._conn.commit()

    async def mark_status(self, article_id: int, status: ExtractionStatus, duplicate_of: int | None = None) -> None:
        await self._conn.execute(
            "UPDATE articles SET extraction_status=?, duplicate_of=? WHERE id=?",
            (status.value, duplicate_of, article_id),
        )
        await self._conn.commit()

    async def get_article(self, article_id: int) -> aiosqlite.Row | None:
        cur = await self._conn.execute("SELECT * FROM articles WHERE id = ?", (article_id,))
        return await cur.fetchone()

    async def list_articles(
        self,
        *,
        query_id: int | None = None,
        query_text: str | None = None,
        language: str | None = None,
        label: str | None = None,
        min_relevance: float | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[aiosqlite.Row]:
        clauses: list[str] = ["a.extraction_status = ?"]
        params: list[Any] = [ExtractionStatus.OK.value]
        if query_id is not None:
            clauses.append("a.query_id = ?")
            params.append(query_id)
        if query_text is not None:
            clauses.append("q.query = ?")
            params.append(query_text)
        if language is not None:
            clauses.append("a.language = ?")
            params.append(language)
        if label is not None:
            clauses.append("s.label = ?")
            params.append(label)
        if min_relevance is not None:
            clauses.append("s.relevance_final >= ?")
            params.append(min_relevance)

        where = " AND ".join(clauses)
        params.extend([limit, offset])
        cur = await self._conn.execute(
            f"""
            SELECT a.*, q.query AS query_text,
                   s.relevance_cosine, s.relevance_llm, s.relevance_final,
                   s.sentiment_llm, s.sentiment_final, s.label, s.model_chat, s.model_embedding
            FROM articles a
            JOIN queries q ON q.id = a.query_id
            JOIN scores s ON s.article_id = a.id
            WHERE {where}
            ORDER BY a.published_at DESC, a.id DESC
            LIMIT ? OFFSET ?
            """,
            params,
        )
        return list(await cur.fetchall())

    # -- embeddings -----------------------------------------------------------

    async def save_embedding(self, article_id: int, vector: bytes, dim: int, model_id: str) -> None:
        await self._conn.execute(
            "INSERT INTO embeddings (article_id, vector, dim, model_id) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(article_id) DO UPDATE SET vector=excluded.vector, dim=excluded.dim, "
            "model_id=excluded.model_id",
            (article_id, vector, dim, model_id),
        )
        await self._conn.commit()

    async def get_query_embeddings(self, query_id: int, model_id: str) -> list[tuple[int, bytes, int]]:
        """Embeddings for all of this query's articles, across every run -- the
        pool near-dup detection compares a new article against, reusing vectors
        already paid for. Scoped to the query only (not the run): the 48h
        recency window deliberately overlaps daily runs, so the same story
        reposted under a different URL a day later must still be caught.

        Also scoped to model_id: if the configured embedding model ever
        changes, older vectors have a different (and possibly differently
        dimensioned) representation and must not be compared against new
        ones -- cosine_similarity would crash on a dimension mismatch.
        """
        cur = await self._conn.execute(
            "SELECT e.article_id, e.vector, e.dim FROM embeddings e JOIN articles a ON a.id = e.article_id "
            "WHERE a.query_id = ? AND a.extraction_status = ? AND e.model_id = ?",
            (query_id, ExtractionStatus.OK.value, model_id),
        )
        rows = await cur.fetchall()
        return [(r["article_id"], r["vector"], r["dim"]) for r in rows]

    # -- scores -----------------------------------------------------------------

    async def save_scores(self, article_id: int, scores: ScoreResult) -> None:
        await self._conn.execute(
            "INSERT INTO scores (article_id, relevance_cosine, relevance_llm, relevance_final, sentiment_llm, "
            "sentiment_final, label, model_chat, model_embedding, created_at) VALUES (?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(article_id) DO UPDATE SET relevance_cosine=excluded.relevance_cosine, "
            "relevance_llm=excluded.relevance_llm, relevance_final=excluded.relevance_final, "
            "sentiment_llm=excluded.sentiment_llm, sentiment_final=excluded.sentiment_final, "
            "label=excluded.label, model_chat=excluded.model_chat, model_embedding=excluded.model_embedding, "
            "created_at=excluded.created_at",
            (
                article_id,
                scores.relevance_cosine,
                scores.relevance_llm,
                scores.relevance_final,
                scores.sentiment_llm,
                scores.sentiment_final,
                scores.label.value,
                scores.model_chat,
                scores.model_embedding,
                utcnow_iso(),
            ),
        )
        await self._conn.commit()

    # -- events (audit trail) ------------------------------------------------

    async def log_event(
        self,
        stage: str,
        level: EventLevel,
        message: str,
        *,
        run_id: int | None = None,
        query_id: int | None = None,
        article_id: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        await self._conn.execute(
            "INSERT INTO events (run_id, query_id, article_id, stage, level, message, payload, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                query_id,
                article_id,
                stage,
                level.value,
                message,
                json.dumps(payload, ensure_ascii=False) if payload is not None else None,
                utcnow_iso(),
            ),
        )
        await self._conn.commit()

    async def list_events(self, run_id: int, limit: int = 500) -> list[aiosqlite.Row]:
        cur = await self._conn.execute(
            "SELECT * FROM events WHERE run_id = ? ORDER BY id ASC LIMIT ?", (run_id, limit)
        )
        return list(await cur.fetchall())
