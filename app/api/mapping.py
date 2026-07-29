"""Row -> response-model conversion, kept out of main.py so route handlers
stay thin and this stays independently testable."""
from __future__ import annotations

import json

import aiosqlite

from app.api.schemas import ArticleOut, ArticleResultOut, EventOut, QueryOut, RelevanceOut, RunOut, SentimentOut


def query_row_to_out(row: aiosqlite.Row) -> QueryOut:
    return QueryOut(
        id=row["id"], query=row["query"], country=row["country"], language=row["language"], enabled=bool(row["enabled"])
    )


def article_row_to_result(row: aiosqlite.Row) -> ArticleResultOut:
    return ArticleResultOut(
        query=row["query_text"],
        article=ArticleOut(
            title=row["title"],
            publisher=row["publisher"],
            url=row["url_canonical"],
            published_at=row["published_at"],
            language=row["language"],
        ),
        relevance=RelevanceOut(
            score=row["relevance_final"],
            cosine=row["relevance_cosine"],
            llm=row["relevance_llm"],
        ),
        sentiment=SentimentOut(
            label=row["label"],
            score=row["sentiment_final"],
            llm=row["sentiment_llm"],
        ),
    )


def run_row_to_out(row: aiosqlite.Row) -> RunOut:
    return RunOut(
        id=row["id"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        status=row["status"],
        queries_total=row["queries_total"],
        articles_discovered=row["articles_discovered"],
        articles_stored=row["articles_stored"],
        articles_dropped=row["articles_dropped"],
        articles_duplicate=row["articles_duplicate"],
        error_message=row["error_message"],
    )


def event_row_to_out(row: aiosqlite.Row) -> EventOut:
    payload = json.loads(row["payload"]) if row["payload"] is not None else None
    return EventOut(
        id=row["id"],
        run_id=row["run_id"],
        query_id=row["query_id"],
        article_id=row["article_id"],
        stage=row["stage"],
        level=row["level"],
        message=row["message"],
        payload=payload,
        ts=row["ts"],
    )
