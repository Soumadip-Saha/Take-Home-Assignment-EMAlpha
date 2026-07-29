"""Ensemble merge: pure, deterministic math combining the cosine and LLM
signals (plan.md §4). No I/O, nothing async -- kept separate from graph.py
so the blend can be re-tuned or re-tested without touching the LLM call.
"""
from __future__ import annotations

from app.config.settings import RelevanceWeights
from app.db.models import SentimentLabel

# Empirically calibrated from real query-vs-article-text cosine similarities
# (not sentence-vs-sentence): unrelated/tangential content clusters ~0.25-0.4,
# clearly relevant content ~0.6-0.7. Not a config knob -- like the embedding
# truncation budget, getting this slightly wrong costs calibration accuracy,
# not correctness, and it's cheap to eyeball-retune here if the underlying
# embedding model changes.
COSINE_FLOOR = 0.25
COSINE_CEILING = 0.70


def rescale_cosine(cosine: float, floor: float = COSINE_FLOOR, ceiling: float = COSINE_CEILING) -> float:
    if ceiling <= floor:
        raise ValueError("ceiling must be greater than floor")
    return max(0.0, min(1.0, (cosine - floor) / (ceiling - floor)))


def compute_relevance(cosine_norm: float, llm_relevance: float, weights: RelevanceWeights) -> float:
    blended = weights.cosine * cosine_norm + weights.llm * llm_relevance
    return max(0.0, min(1.0, blended))


def damp(relevance: float) -> float:
    """Confidence weight for sentiment: linear in relevance, so a tangentially
    relevant article can't inject a confident sentiment signal (plan.md §4)."""
    return relevance


def compute_sentiment(llm_sentiment: float, relevance: float) -> float:
    return llm_sentiment * damp(relevance)


def label_from_sentiment(sentiment: float, neutral_band: float) -> SentimentLabel:
    if sentiment > neutral_band:
        return SentimentLabel.POSITIVE
    if sentiment < -neutral_band:
        return SentimentLabel.NEGATIVE
    return SentimentLabel.NEUTRAL
