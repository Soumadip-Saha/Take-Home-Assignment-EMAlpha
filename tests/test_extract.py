from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.extraction import extract as extract_module
from app.extraction.extract import _detect_language, _normalize_date, extract_content

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.asyncio
async def test_extracts_japanese_article_text_title_language_and_publisher():
    html = (FIXTURES / "article_ja.html").read_text(encoding="utf-8")
    result = await extract_content(html, "https://www.nikkei.com/article/example/")

    assert result is not None
    assert "日本銀行は29日から30日にかけて" in result.text
    assert result.title == "日本銀行、金融政策を維持 利上げは見送り"
    assert result.language == "ja"
    assert result.publisher == "日本経済新聞"
    assert result.published_at == "2026-07-15T00:00:00+00:00"
    assert len(result.content_hash) == 64


@pytest.mark.asyncio
async def test_extracts_hungarian_article_and_detects_hungarian_language():
    html = (FIXTURES / "article_hu.html").read_text(encoding="utf-8")
    result = await extract_content(html, "https://www.portfolio.hu/article/example/")

    assert result is not None
    assert "Magyar Nemzeti Bank" in result.text
    assert result.language == "hu"
    assert result.publisher == "Portfolio.hu"


@pytest.mark.asyncio
async def test_returns_none_for_html_with_no_body_content():
    html = "<html><head><title>Empty</title></head><body></body></html>"
    result = await extract_content(html, "https://example.com/empty")
    assert result is None


@pytest.mark.asyncio
async def test_content_hash_is_deterministic_for_same_text():
    html = (FIXTURES / "article_ja.html").read_text(encoding="utf-8")
    r1 = await extract_content(html, "https://www.nikkei.com/article/example/")
    r2 = await extract_content(html, "https://www.nikkei.com/article/example/")
    assert r1.content_hash == r2.content_hash


@pytest.mark.asyncio
async def test_extract_content_returns_none_for_whitespace_only_text(monkeypatch):
    monkeypatch.setattr(
        extract_module.trafilatura, "extract", lambda *a, **kw: json.dumps({"text": "   \n\t  "})
    )
    result = await extract_content("<html>irrelevant, trafilatura is mocked</html>", "https://example.com/x")
    assert result is None


def test_detect_language_returns_none_for_undetectable_text():
    assert _detect_language("12345 !@#$% 67890") is None


def test_normalize_date_returns_none_for_missing_or_unparseable_date():
    assert _normalize_date(None) is None
    assert _normalize_date("") is None
    assert _normalize_date("not-a-date") is None
    assert _normalize_date("2026/07/15") is None  # wrong format (trafilatura always emits YYYY-MM-DD)
