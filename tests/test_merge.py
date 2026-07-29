from __future__ import annotations

import pytest

from app.config.settings import RelevanceWeights
from app.db.models import SentimentLabel
from app.scoring.merge import (
    compute_relevance,
    compute_sentiment,
    damp,
    label_from_sentiment,
    rescale_cosine,
)


def test_rescale_cosine_clamps_below_floor_to_zero():
    assert rescale_cosine(0.0, floor=0.25, ceiling=0.70) == 0.0
    assert rescale_cosine(0.1, floor=0.25, ceiling=0.70) == 0.0


def test_rescale_cosine_clamps_above_ceiling_to_one():
    assert rescale_cosine(0.9, floor=0.25, ceiling=0.70) == 1.0


def test_rescale_cosine_linear_in_between():
    # midpoint of [0.25, 0.70] -> 0.5
    assert rescale_cosine(0.475, floor=0.25, ceiling=0.70) == pytest.approx(0.5)


def test_rescale_cosine_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        rescale_cosine(0.5, floor=0.7, ceiling=0.25)


def test_compute_relevance_uses_configured_weights():
    weights = RelevanceWeights(cosine=0.35, llm=0.65)
    relevance = compute_relevance(cosine_norm=1.0, llm_relevance=0.0, weights=weights)
    assert relevance == pytest.approx(0.35)

    relevance2 = compute_relevance(cosine_norm=0.0, llm_relevance=1.0, weights=weights)
    assert relevance2 == pytest.approx(0.65)


def test_compute_relevance_is_clamped_to_unit_interval():
    weights = RelevanceWeights(cosine=0.5, llm=0.5)
    assert compute_relevance(cosine_norm=1.0, llm_relevance=1.0, weights=weights) == pytest.approx(1.0)


def test_damp_is_linear_identity():
    assert damp(0.0) == 0.0
    assert damp(0.5) == 0.5
    assert damp(1.0) == 1.0


def test_compute_sentiment_scales_by_relevance():
    assert compute_sentiment(llm_sentiment=1.0, relevance=1.0) == pytest.approx(1.0)
    assert compute_sentiment(llm_sentiment=1.0, relevance=0.0) == pytest.approx(0.0)
    assert compute_sentiment(llm_sentiment=1.0, relevance=0.5) == pytest.approx(0.5)


def test_compute_sentiment_preserves_sign():
    assert compute_sentiment(llm_sentiment=-0.8, relevance=0.5) == pytest.approx(-0.4)


def test_label_from_sentiment_thresholds():
    assert label_from_sentiment(0.2, neutral_band=0.15) == SentimentLabel.POSITIVE
    assert label_from_sentiment(-0.2, neutral_band=0.15) == SentimentLabel.NEGATIVE
    assert label_from_sentiment(0.1, neutral_band=0.15) == SentimentLabel.NEUTRAL
    assert label_from_sentiment(-0.1, neutral_band=0.15) == SentimentLabel.NEUTRAL
    assert label_from_sentiment(0.0, neutral_band=0.15) == SentimentLabel.NEUTRAL


def test_label_from_sentiment_boundary_is_exclusive():
    # exactly at the band edge is still neutral (strict > / < in the plan's formula)
    assert label_from_sentiment(0.15, neutral_band=0.15) == SentimentLabel.NEUTRAL
    assert label_from_sentiment(-0.15, neutral_band=0.15) == SentimentLabel.NEUTRAL
