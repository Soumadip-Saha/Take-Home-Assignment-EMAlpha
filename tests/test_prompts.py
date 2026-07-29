from __future__ import annotations

from app.scoring.prompts import _MAX_PROMPT_CHARS, _truncate_for_prompt, build_messages


def test_truncate_leaves_short_text_untouched():
    text = "short article text"
    assert _truncate_for_prompt(text) == text


def test_truncate_keeps_head_and_tail_of_long_text():
    text = "H" * 15000 + "M" * 15000 + "T" * 15000
    truncated = _truncate_for_prompt(text)
    assert truncated.startswith("H" * 100)
    assert truncated.endswith("T" * 100)
    assert "M" * 100 not in truncated
    assert len(truncated) <= _MAX_PROMPT_CHARS + len("\n...\n")


def test_build_messages_truncates_pathologically_long_article_text():
    huge_text = "X" * 100000
    messages = build_messages("query", "title", huge_text)
    human_content = messages[1].content
    assert len(human_content) < len(huge_text)
