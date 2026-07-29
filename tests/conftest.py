from __future__ import annotations

import pytest_asyncio

from app.db.database import open_database
from app.db.repository import Repository


@pytest_asyncio.fixture
async def repo(tmp_path):
    db_path = str(tmp_path / "test.db")
    async with open_database(db_path) as conn:
        yield Repository(conn)
