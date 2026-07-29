"""Read-only API service. This module never calls a write method on the
repository -- the worker/api split (plan.md §3) is enforced at the
application level (only read/list/get methods are used here), not by an
OS-level read-only file handle; see ARCHITECTURE.md for that tradeoff.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from app.api.mapping import article_row_to_result, event_row_to_out, query_row_to_out, run_row_to_out
from app.api.schemas import ArticleResultOut, EventOut, QueryOut, RunOut
from app.config.settings import get_pipeline_config, get_settings
from app.db.database import open_database
from app.db.repository import Repository
from app.logging_conf import configure_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    # relevance_min_store is deliberately not applied at storage time (the
    # worker stores everything); it's the API's default relevance floor,
    # applied at query time so it can be re-tuned without re-running the
    # pipeline (plan.md's open question #3).
    app.state.default_min_relevance = get_pipeline_config().scoring.relevance_min_store
    async with open_database(settings.db_path) as conn:
        app.state.repo = Repository(conn)
        yield


app = FastAPI(title="local-news-pipeline-api", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/queries", response_model=list[QueryOut])
async def list_queries() -> list[QueryOut]:
    rows = await app.state.repo.list_queries()
    return [query_row_to_out(r) for r in rows]


@app.get("/articles", response_model=list[ArticleResultOut])
async def list_articles(
    query: str | None = Query(None, description="Filter by exact query text, e.g. 'Bank of Japan monetary policy'"),
    language: str | None = Query(None, description="Filter by detected article language, e.g. 'ja'"),
    label: str | None = Query(None, description="Filter by sentiment label: Positive | Neutral | Negative"),
    min_relevance: float | None = Query(
        None, ge=0.0, le=1.0, description="Minimum relevance_final score; defaults to scoring.relevance_min_store"
    ),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> list[ArticleResultOut]:
    effective_min_relevance = min_relevance if min_relevance is not None else app.state.default_min_relevance
    rows = await app.state.repo.list_articles(
        query_text=query,
        language=language,
        label=label,
        min_relevance=effective_min_relevance,
        limit=limit,
        offset=offset,
    )
    return [article_row_to_result(r) for r in rows]


@app.get("/runs", response_model=list[RunOut])
async def list_runs(limit: int = Query(20, ge=1, le=100)) -> list[RunOut]:
    rows = await app.state.repo.list_runs(limit=limit)
    return [run_row_to_out(r) for r in rows]


@app.get("/runs/{run_id}", response_model=RunOut)
async def get_run(run_id: int) -> RunOut:
    row = await app.state.repo.get_run(run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="run not found")
    return run_row_to_out(row)


@app.get("/runs/{run_id}/events", response_model=list[EventOut])
async def list_run_events(run_id: int, limit: int = Query(200, ge=1, le=1000)) -> list[EventOut]:
    run = await app.state.repo.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    rows = await app.state.repo.list_events(run_id, limit=limit)
    return [event_row_to_out(r) for r in rows]
