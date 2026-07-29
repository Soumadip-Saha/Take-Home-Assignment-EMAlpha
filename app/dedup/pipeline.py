"""Dedup orchestration: exact (content-hash) check first, then near-duplicate
(embedding cosine) over the query's already-accepted articles in this run.
Exact URL dedup needs no call here -- it's enforced for free by the DB's
UNIQUE(query_id, url_hash) constraint at claim time (see repository.claim_article).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.db.repository import Repository
from app.dedup.near_duplicate import find_near_duplicate
from app.embeddings.vectors import bytes_to_vector


@dataclass(slots=True)
class DedupResult:
    duplicate_of: int | None
    reason: str | None  # "content_hash" | "near_duplicate"
    similarity: float | None = None

    @property
    def is_duplicate(self) -> bool:
        return self.duplicate_of is not None


async def check_duplicate(
    repo: Repository,
    *,
    query_id: int,
    article_id: int,
    content_hash: str,
    embedding: np.ndarray,
    embedding_model_id: str,
    near_duplicate_threshold: float,
) -> DedupResult:
    exact_match = await repo.find_by_content_hash(query_id, content_hash, exclude_article_id=article_id)
    if exact_match is not None:
        return DedupResult(duplicate_of=exact_match, reason="content_hash")

    pool = await repo.get_query_embeddings(query_id, embedding_model_id)
    pool_vectors = [
        (aid, bytes_to_vector(vec_bytes, dim)) for aid, vec_bytes, dim in pool if aid != article_id
    ]
    match = find_near_duplicate(embedding, pool_vectors, near_duplicate_threshold)
    if match is not None:
        return DedupResult(duplicate_of=match.article_id, reason="near_duplicate", similarity=match.similarity)

    return DedupResult(duplicate_of=None, reason=None)
