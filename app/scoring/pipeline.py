"""Scoring orchestration: cosine(query, article) + one LLM assessment call,
combined via the ensemble merge. Both embeddings are expected precomputed
(the article's is the same vector already saved for dedup in Phase 4; the
query's is computed once per query and reused across its whole article
batch) -- this module never calls the embeddings API itself.
"""
from __future__ import annotations

import numpy as np
from langgraph.graph.state import CompiledStateGraph

from app.config.settings import RelevanceWeights
from app.db.models import ScoreResult
from app.embeddings.vectors import cosine_similarity
from app.scoring.graph import score_with_llm
from app.scoring.merge import compute_relevance, compute_sentiment, label_from_sentiment, rescale_cosine


async def score_article(
    graph: CompiledStateGraph,
    *,
    query: str,
    query_embedding: np.ndarray,
    article_title: str,
    article_text: str,
    article_embedding: np.ndarray,
    relevance_weights: RelevanceWeights,
    sentiment_neutral_band: float,
    model_chat: str,
    model_embedding: str,
) -> ScoreResult:
    cosine = cosine_similarity(query_embedding, article_embedding)
    cosine_norm = rescale_cosine(cosine)

    assessment = await score_with_llm(graph, query, article_title, article_text)

    relevance_final = compute_relevance(cosine_norm, assessment.relevance, relevance_weights)
    sentiment_final = compute_sentiment(assessment.sentiment, relevance_final)
    label = label_from_sentiment(sentiment_final, sentiment_neutral_band)

    return ScoreResult(
        relevance_cosine=cosine,
        relevance_llm=assessment.relevance,
        relevance_final=relevance_final,
        sentiment_llm=assessment.sentiment,
        sentiment_final=sentiment_final,
        label=label,
        model_chat=model_chat,
        model_embedding=model_embedding,
    )
