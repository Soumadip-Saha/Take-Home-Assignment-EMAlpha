"""OpenAI embeddings with head+tail truncation.

Long articles can exceed the embedding model's context window (plan.md risk
#4). We truncate to a fixed character budget rather than the full text:
head captures the lede/thesis, tail captures the conclusion, and the middle
(often the most redundant part of a news article) is dropped. This is a
documented limitation, not a config knob -- getting it wrong costs accuracy,
not correctness, so it doesn't need to be tunable for a V0.
"""
from __future__ import annotations

from openai import AsyncOpenAI

_MAX_EMBED_CHARS = 6000
_HEAD_RATIO = 0.7


def truncate_for_embedding(text: str, max_chars: int = _MAX_EMBED_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * _HEAD_RATIO)
    tail_len = max_chars - head_len
    return f"{text[:head_len]}\n...\n{text[-tail_len:]}"


async def embed_text(client: AsyncOpenAI, text: str, model: str) -> list[float]:
    resp = await client.embeddings.create(model=model, input=truncate_for_embedding(text))
    return resp.data[0].embedding
