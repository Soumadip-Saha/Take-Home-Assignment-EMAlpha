from __future__ import annotations

import numpy as np
import pytest

from app.config.settings import RelevanceWeights
from app.db.models import SentimentLabel
from app.scoring.graph import ArticleAssessment, build_scoring_graph
from app.scoring.merge import COSINE_CEILING, COSINE_FLOOR
from app.scoring.pipeline import score_article


class _FakeStructuredRunnable:
    def __init__(self, result: ArticleAssessment) -> None:
        self._result = result

    async def ainvoke(self, messages):
        return self._result


class _FakeChatModel:
    def __init__(self, result: ArticleAssessment) -> None:
        self._structured = _FakeStructuredRunnable(result)

    def with_structured_output(self, schema):
        return self._structured


@pytest.mark.asyncio
async def test_score_article_end_to_end_matches_manual_merge_math():
    # identical vectors -> cosine 1.0 -> above ceiling -> cosine_norm clamps to 1.0
    query_vec = np.array([1.0, 0.0], dtype=np.float32)
    article_vec = np.array([1.0, 0.0], dtype=np.float32)

    fake_assessment = ArticleAssessment(relevance=0.8, sentiment=0.6, reasoning="on topic and positive")
    graph = build_scoring_graph(_FakeChatModel(fake_assessment))
    weights = RelevanceWeights(cosine=0.35, llm=0.65)

    result = await score_article(
        graph,
        query="q",
        query_embedding=query_vec,
        article_title="t",
        article_text="body",
        article_embedding=article_vec,
        relevance_weights=weights,
        sentiment_neutral_band=0.15,
        model_chat="gpt-4o-mini",
        model_embedding="text-embedding-3-small",
    )

    assert result.relevance_cosine == pytest.approx(1.0)
    assert result.relevance_llm == 0.8
    expected_relevance = 0.35 * 1.0 + 0.65 * 0.8
    assert result.relevance_final == pytest.approx(expected_relevance)
    expected_sentiment = 0.6 * expected_relevance
    assert result.sentiment_final == pytest.approx(expected_sentiment)
    assert result.label == SentimentLabel.POSITIVE
    assert result.model_chat == "gpt-4o-mini"
    assert result.model_embedding == "text-embedding-3-small"


@pytest.mark.asyncio
async def test_score_article_low_relevance_damps_sentiment_toward_neutral():
    # orthogonal vectors -> cosine 0.0 -> below floor -> cosine_norm 0.0
    query_vec = np.array([1.0, 0.0], dtype=np.float32)
    article_vec = np.array([0.0, 1.0], dtype=np.float32)

    fake_assessment = ArticleAssessment(relevance=0.1, sentiment=0.9, reasoning="barely related but the LLM is confident")
    graph = build_scoring_graph(_FakeChatModel(fake_assessment))
    weights = RelevanceWeights(cosine=0.35, llm=0.65)

    result = await score_article(
        graph,
        query="q",
        query_embedding=query_vec,
        article_title="t",
        article_text="body",
        article_embedding=article_vec,
        relevance_weights=weights,
        sentiment_neutral_band=0.15,
        model_chat="gpt-4o-mini",
        model_embedding="text-embedding-3-small",
    )

    # low relevance_final should heavily damp a confident sentiment toward neutral
    assert result.relevance_final < 0.2
    assert result.sentiment_final < 0.2
    assert result.label == SentimentLabel.NEUTRAL


def test_cosine_calibration_constants_are_sane():
    assert 0.0 <= COSINE_FLOOR < COSINE_CEILING <= 1.0
