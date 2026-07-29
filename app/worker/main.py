"""Worker service: sole DB writer. Exposes POST /runs for the scheduler to
trigger; no other routes, and no published port (see docker-compose.yml) --
only the scheduler and, indirectly, the read-only api service's separate
connection to the same DB file need to reach it.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI
from pydantic import BaseModel

from app.config.settings import get_pipeline_config, get_settings
from app.db.database import open_database
from app.db.repository import Repository
from app.logging_conf import configure_logging
from app.scoring.graph import build_scoring_graph
from app.worker.pipeline import RunSummary, run_pipeline

logger = logging.getLogger(__name__)


async def validate_models(
    embed_client: AsyncOpenAI, chat_model: ChatOpenAI, embedding_model: str, chat_model_id: str
) -> None:
    """Converts a mid-run 404 on a bad model ID into an immediate, readable
    startup failure (plan.md risk #5)."""
    try:
        await embed_client.embeddings.create(model=embedding_model, input="startup validation")
    except Exception as exc:
        raise RuntimeError(f"embedding model '{embedding_model}' failed validation at startup: {exc}") from exc
    try:
        await chat_model.ainvoke("respond with the single word: ok")
    except Exception as exc:
        raise RuntimeError(f"chat model '{chat_model_id}' failed validation at startup: {exc}") from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    pipeline_cfg = get_pipeline_config()

    async with (
        open_database(settings.db_path) as conn,
        httpx.AsyncClient() as http_client,
        AsyncOpenAI(api_key=settings.openai_api_key) as embed_client,
    ):
        repo = Repository(conn)
        chat_model = ChatOpenAI(model=pipeline_cfg.models.chat, api_key=settings.openai_api_key, temperature=0)
        chat_graph = build_scoring_graph(chat_model)

        if pipeline_cfg.models.validate_on_startup:
            await validate_models(embed_client, chat_model, pipeline_cfg.models.embedding, pipeline_cfg.models.chat)
            logger.info(
                "model validation passed",
                extra={"chat_model": pipeline_cfg.models.chat, "embedding_model": pipeline_cfg.models.embedding},
            )

        app.state.repo = repo
        app.state.http_client = http_client
        app.state.embed_client = embed_client
        app.state.chat_graph = chat_graph
        app.state.pipeline_cfg = pipeline_cfg

        yield


app = FastAPI(title="local-news-pipeline-worker", lifespan=lifespan)


class RunResponse(BaseModel):
    run_id: int
    status: str
    queries_total: int
    queries_failed: int
    discovered: int
    stored: int
    dropped: int
    duplicate: int


@app.post("/runs", response_model=RunResponse)
async def trigger_run() -> RunResponse:
    summary: RunSummary = await run_pipeline(
        repo=app.state.repo,
        http_client=app.state.http_client,
        embed_client=app.state.embed_client,
        chat_graph=app.state.chat_graph,
        pipeline_cfg=app.state.pipeline_cfg,
    )
    return RunResponse(
        run_id=summary.run_id,
        status=summary.status.value,
        queries_total=summary.queries_total,
        queries_failed=summary.queries_failed,
        discovered=summary.counters.discovered,
        stored=summary.counters.stored,
        dropped=summary.counters.dropped,
        duplicate=summary.counters.duplicate,
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
