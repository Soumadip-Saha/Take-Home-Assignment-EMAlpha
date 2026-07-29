"""LangGraph scoring graph: a single node that asks the chat model for a
structured relevance + sentiment assessment. One node still earns its keep
here over a bare `.invoke()` call -- LangGraph's node-level RetryPolicy gives
us backoff-on-transient-failure for free, and the graph shape is the natural
place to hang a future stage (e.g. a translation or fact-check node) without
restructuring the caller.

The ensemble merge (cosine blend, sentiment damping) is deliberately NOT a
graph node -- it's pure, deterministic math with no I/O, so it lives in
merge.py and runs after the graph returns (see plan.md §4/§8).
"""
from __future__ import annotations

from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field

from app.scoring.prompts import build_messages


class ArticleAssessment(BaseModel):
    relevance: float = Field(
        ge=0.0, le=1.0, description="How much the article is genuinely about the query's subject."
    )
    sentiment: float = Field(
        ge=-1.0, le=1.0, description="Sentiment of the news with respect to the query's subject specifically."
    )
    reasoning: str = Field(description="One-sentence justification citing specific evidence from the article.")


class ScoringState(TypedDict, total=False):
    query: str
    article_title: str
    article_text: str
    relevance: float
    sentiment: float
    reasoning: str


def build_scoring_graph(chat_model: ChatOpenAI) -> CompiledStateGraph:
    structured_model = chat_model.with_structured_output(ArticleAssessment)

    async def assess(state: ScoringState) -> dict:
        messages = build_messages(state["query"], state["article_title"], state["article_text"])
        result: ArticleAssessment = await structured_model.ainvoke(messages)
        return {"relevance": result.relevance, "sentiment": result.sentiment, "reasoning": result.reasoning}

    builder = StateGraph(ScoringState)
    builder.add_node("assess", assess, retry_policy=RetryPolicy(max_attempts=3))
    builder.add_edge(START, "assess")
    builder.add_edge("assess", END)
    return builder.compile()


async def score_with_llm(
    graph: CompiledStateGraph, query: str, article_title: str, article_text: str
) -> ArticleAssessment:
    result = await graph.ainvoke(
        {"query": query, "article_title": article_title, "article_text": article_text}
    )
    return ArticleAssessment(relevance=result["relevance"], sentiment=result["sentiment"], reasoning=result["reasoning"])
