from __future__ import annotations

import numpy as np
import pytest

from app.embeddings.vectors import bytes_to_vector, cosine_similarity, vector_to_bytes


def test_vector_roundtrip_preserves_values():
    vec = np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32)
    data = vector_to_bytes(vec)
    restored = bytes_to_vector(data, dim=4)
    assert restored.tolist() == pytest.approx(vec.tolist())


def test_vector_to_bytes_accepts_plain_list():
    data = vector_to_bytes([1.0, 2.0, 3.0])
    restored = bytes_to_vector(data, dim=3)
    assert restored.tolist() == pytest.approx([1.0, 2.0, 3.0])


def test_bytes_to_vector_rejects_dim_mismatch():
    data = vector_to_bytes([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        bytes_to_vector(data, dim=4)


def test_cosine_similarity_identical_vectors_is_one():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(a, a) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors_is_zero():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_opposite_vectors_is_negative_one():
    a = np.array([1.0, 1.0], dtype=np.float32)
    b = np.array([-1.0, -1.0], dtype=np.float32)
    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_cosine_similarity_zero_vector_returns_zero_not_nan():
    a = np.zeros(3, dtype=np.float32)
    b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(a, b) == 0.0
