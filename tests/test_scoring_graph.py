from __future__ import annotations

import pytest

from app.scoring.graph import ArticleAssessment, build_scoring_graph, score_with_llm


class _FakeStructuredRunnable:
    def __init__(self, result: ArticleAssessment) -> None:
        self._result = result
        self.calls: list = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return self._result


class _FakeChatModel:
    def __init__(self, result: ArticleAssessment) -> None:
        self.structured = _FakeStructuredRunnable(result)

    def with_structured_output(self, schema):
        assert schema is ArticleAssessment
        return self.structured


@pytest.mark.asyncio
async def test_score_with_llm_returns_structured_assessment():
    fake_result = ArticleAssessment(relevance=0.8, sentiment=0.3, reasoning="clearly about the topic")
    chat_model = _FakeChatModel(fake_result)
    graph = build_scoring_graph(chat_model)

    assessment = await score_with_llm(graph, "日本銀行 金融政策", "title", "article text")

    assert assessment.relevance == 0.8
    assert assessment.sentiment == 0.3
    assert assessment.reasoning == "clearly about the topic"


@pytest.mark.asyncio
async def test_score_with_llm_passes_query_title_and_text_into_the_prompt():
    fake_result = ArticleAssessment(relevance=0.5, sentiment=0.0, reasoning="r")
    chat_model = _FakeChatModel(fake_result)
    graph = build_scoring_graph(chat_model)

    await score_with_llm(graph, "MY QUERY", "MY TITLE", "MY BODY TEXT")

    [messages] = chat_model.structured.calls
    human_content = messages[1].content
    assert "MY QUERY" in human_content
    assert "MY TITLE" in human_content
    assert "MY BODY TEXT" in human_content


def test_article_assessment_rejects_out_of_range_relevance():
    with pytest.raises(Exception):
        ArticleAssessment(relevance=1.5, sentiment=0.0, reasoning="r")


def test_article_assessment_rejects_out_of_range_sentiment():
    with pytest.raises(Exception):
        ArticleAssessment(relevance=0.5, sentiment=-2.0, reasoning="r")
