from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.embeddings.client import embed_text, truncate_for_embedding


def test_truncate_leaves_short_text_untouched():
    text = "short article text"
    assert truncate_for_embedding(text, max_chars=6000) == text


def test_truncate_keeps_head_and_tail_of_long_text():
    text = "H" * 5000 + "M" * 5000 + "T" * 5000
    truncated = truncate_for_embedding(text, max_chars=6000)
    assert truncated.startswith("H" * 100)
    assert truncated.endswith("T" * 100)
    assert "M" * 100 not in truncated
    assert len(truncated) <= 6000 + len("\n...\n")


class _FakeEmbeddingsAPI:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def create(self, model: str, input: str):  # noqa: A002 - matches openai SDK's kwarg name
        self.calls.append((model, input))
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])])


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.embeddings = _FakeEmbeddingsAPI()


@pytest.mark.asyncio
async def test_embed_text_calls_api_with_truncated_input_and_returns_vector():
    client = _FakeOpenAIClient()
    long_text = "X" * 20000

    vector = await embed_text(client, long_text, model="text-embedding-3-small")

    assert vector == [0.1, 0.2, 0.3]
    assert len(client.embeddings.calls) == 1
    called_model, called_input = client.embeddings.calls[0]
    assert called_model == "text-embedding-3-small"
    assert len(called_input) <= 6000 + len("\n...\n")
