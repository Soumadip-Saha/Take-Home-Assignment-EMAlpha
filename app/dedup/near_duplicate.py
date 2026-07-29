"""Near-duplicate detection via cosine similarity over embeddings already
computed for relevance scoring -- no extra API cost, per plan.md's dedup
design (§1, §4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.embeddings.vectors import cosine_similarity


@dataclass(slots=True)
class NearDuplicateMatch:
    article_id: int
    similarity: float


def find_near_duplicate(
    candidate: np.ndarray,
    pool: list[tuple[int, np.ndarray]],
    threshold: float,
) -> NearDuplicateMatch | None:
    best: NearDuplicateMatch | None = None
    for article_id, vector in pool:
        similarity = cosine_similarity(candidate, vector)
        if best is None or similarity > best.similarity:
            best = NearDuplicateMatch(article_id=article_id, similarity=similarity)

    if best is not None and best.similarity >= threshold:
        return best
    return None
