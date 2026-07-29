"""Prompt for the single LLM assessment call: relevance + sentiment together,
matching the data flow in plan.md §2 (step 7 is one combined LLM step; the
ensemble merge in §4/§8 is separate, pure-Python math over its output).
"""
from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

# Chat models tolerate far more context than the embedding model, but a
# pathological extraction (e.g. a live-blog or multi-article page mistaken
# for one article) could still produce something very large -- cap it for
# cost/latency, mirroring the same guard embeddings/client.py applies for
# the same underlying risk.
_MAX_PROMPT_CHARS = 20000
_HEAD_RATIO = 0.7

SYSTEM_PROMPT = """\
You are a financial news analyst. Given a search query and a news article \
(which may be in a different language than the query), assess two things:

1. RELEVANCE (0.0 to 1.0): How much the article is genuinely *about* the \
query's subject -- not just whether the query's keywords appear in it. A \
passing mention, a different entity with a similar name, or an article \
that only tangentially touches the topic should score low. An article \
substantively about the query's subject should score high, even if the \
wording differs a lot from the query (e.g. it's in another language, or \
uses synonyms/pronouns).

2. SENTIMENT (-1.0 to 1.0): The sentiment *of the news itself, with respect \
to the query's subject* -- not the article's overall writing tone, and not \
sentiment toward some other entity mentioned in passing. The same news can \
be positive for one entity and negative for another: a central bank rate \
hike is typically positive news for savers/the currency but negative news \
for borrowers/heavily-indebted firms. Judge sentiment strictly from the \
query subject's perspective. If the article is irrelevant to the query, \
sentiment should be close to 0.0.

Respond with your structured assessment and a one-sentence reasoning that \
names the specific evidence in the article for both scores.\
"""


def _truncate_for_prompt(text: str, max_chars: int = _MAX_PROMPT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * _HEAD_RATIO)
    tail_len = max_chars - head_len
    return f"{text[:head_len]}\n...\n{text[-tail_len:]}"


def build_messages(query: str, article_title: str, article_text: str) -> list[BaseMessage]:
    human = (
        f"QUERY: {query}\n\n"
        f"ARTICLE TITLE: {article_title}\n\n"
        f"ARTICLE TEXT:\n{_truncate_for_prompt(article_text)}"
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=human)]
