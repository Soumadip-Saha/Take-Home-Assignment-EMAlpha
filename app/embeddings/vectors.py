"""Vector (de)serialization for the embeddings BLOB column, and cosine
similarity -- the one piece of math both relevance scoring and near-dup
detection share.
"""
from __future__ import annotations

import numpy as np


def vector_to_bytes(vector: list[float] | np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def bytes_to_vector(data: bytes, dim: int) -> np.ndarray:
    vec = np.frombuffer(data, dtype=np.float32)
    if vec.shape[0] != dim:
        raise ValueError(f"expected a {dim}-dim vector, got {vec.shape[0]}")
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)
