"""Connection handling: WAL mode so the worker (writer) and api (reader)
can hit the same SQLite file concurrently without blocking each other.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import aiosqlite

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


async def _configure_connection(conn: aiosqlite.Connection) -> None:
    await conn.execute("PRAGMA journal_mode=WAL")
    await conn.execute("PRAGMA synchronous=NORMAL")
    await conn.execute("PRAGMA foreign_keys=ON")
    await conn.execute("PRAGMA busy_timeout=5000")


async def connect(db_path: str) -> aiosqlite.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(db_path)
    conn.row_factory = aiosqlite.Row
    await _configure_connection(conn)
    return conn


async def init_schema(conn: aiosqlite.Connection) -> None:
    await conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
    await conn.commit()


@asynccontextmanager
async def open_database(db_path: str) -> AsyncIterator[aiosqlite.Connection]:
    conn = await connect(db_path)
    try:
        await init_schema(conn)
        yield conn
    finally:
        await conn.close()
