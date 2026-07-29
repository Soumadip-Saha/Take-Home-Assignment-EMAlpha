"""URL canonicalization + hashing -- the basis of exact-duplicate detection.

Two RSS entries (or the same story reposted) often resolve to URLs that
differ only in tracking params or a trailing slash; canonicalizing before
hashing collapses those to the same url_hash so the DB's UNIQUE constraint
catches them.
"""
from __future__ import annotations

import hashlib
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAMS = {"fbclid", "gclid", "gclsrc", "mc_cid", "mc_eid", "ref_src", "ref", "igshid", "spm", "cmp"}


def canonicalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/") or "/"

    query_pairs = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith(_TRACKING_PARAM_PREFIXES) and k.lower() not in _TRACKING_PARAMS
    )
    query = urlencode(query_pairs)

    return urlunsplit((scheme, netloc, path, query, ""))  # fragment dropped


def hash_url(url_canonical: str) -> str:
    return hashlib.sha256(url_canonical.encode("utf-8")).hexdigest()
