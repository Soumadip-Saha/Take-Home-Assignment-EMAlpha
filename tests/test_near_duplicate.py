from __future__ import annotations

import numpy as np

from app.dedup.near_duplicate import find_near_duplicate


def test_returns_none_when_pool_is_empty():
    candidate = np.array([1.0, 0.0], dtype=np.float32)
    assert find_near_duplicate(candidate, [], threshold=0.9) is None


def test_returns_none_when_nothing_meets_threshold():
    candidate = np.array([1.0, 0.0], dtype=np.float32)
    pool = [(1, np.array([0.0, 1.0], dtype=np.float32))]  # orthogonal -> similarity 0
    assert find_near_duplicate(candidate, pool, threshold=0.9) is None


def test_finds_match_above_threshold():
    candidate = np.array([1.0, 0.0], dtype=np.float32)
    pool = [
        (1, np.array([0.0, 1.0], dtype=np.float32)),  # sim 0
        (2, np.array([0.99, 0.01], dtype=np.float32)),  # sim ~1
    ]
    match = find_near_duplicate(candidate, pool, threshold=0.92)
    assert match is not None
    assert match.article_id == 2
    assert match.similarity > 0.92


def test_returns_the_single_best_match_not_just_first_above_threshold():
    candidate = np.array([1.0, 0.0], dtype=np.float32)
    pool = [
        (1, np.array([0.95, 0.05], dtype=np.float32)),
        (2, np.array([0.999, 0.001], dtype=np.float32)),
        (3, np.array([0.93, 0.07], dtype=np.float32)),
    ]
    match = find_near_duplicate(candidate, pool, threshold=0.9)
    assert match.article_id == 2


def test_exact_threshold_boundary_is_inclusive():
    candidate = np.array([1.0, 0.0], dtype=np.float32)
    same = np.array([1.0, 0.0], dtype=np.float32)
    match = find_near_duplicate(candidate, [(1, same)], threshold=1.0)
    assert match is not None
    assert match.article_id == 1
