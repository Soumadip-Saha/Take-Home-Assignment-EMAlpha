from __future__ import annotations

from app.discovery.canonicalize import canonicalize_url, hash_url


def test_strips_tracking_params_and_sorts_remaining():
    a = canonicalize_url("https://example.com/a?utm_source=x&id=2&utm_campaign=y&id2=1")
    assert a == "https://example.com/a?id=2&id2=1"


def test_drops_fragment_and_trailing_slash():
    a = canonicalize_url("https://Example.com/article/#section-2")
    assert a == "https://example.com/article"


def test_removes_known_tracking_params_individually():
    a = canonicalize_url("https://example.com/a?fbclid=abc&gclid=def&real=1")
    assert a == "https://example.com/a?real=1"


def test_removes_tracking_params_regardless_of_case():
    a = canonicalize_url("https://example.com/a?FBCLID=abc&real=1")
    b = canonicalize_url("https://example.com/a?fbclid=abc&real=1")
    assert a == b == "https://example.com/a?real=1"


def test_equivalent_urls_canonicalize_identically():
    a = canonicalize_url("https://example.com/story/?utm_source=twitter")
    b = canonicalize_url("HTTPS://EXAMPLE.com/story?utm_source=facebook&utm_medium=social")
    assert a == b == "https://example.com/story"


def test_hash_is_stable_and_sensitive_to_content():
    u1 = canonicalize_url("https://example.com/a")
    u2 = canonicalize_url("https://example.com/b")
    assert hash_url(u1) == hash_url(u1)
    assert hash_url(u1) != hash_url(u2)
    assert len(hash_url(u1)) == 64  # sha256 hex digest
