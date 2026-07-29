"""Structured (JSON-lines) logging to stdout.

Container-friendly: no log files to manage, one JSON object per line so any
log aggregator can ingest it without a parser. Pipeline code attaches
correlation fields (run_id, query_id, article_id, stage) via `extra=`; they
ride along in the output automatically, mirroring the `events` DB table so
console logs and the audit trail carry the same correlation keys.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

_STANDARD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__.keys())


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extras = {k: v for k, v in record.__dict__.items() if k not in _STANDARD_ATTRS}
        # extras first, built-ins second: an extra={"message": ...} or
        # extra={"level": ...} from caller code must never clobber the
        # record's actual level/message/logger/ts.
        payload = {**extras, **payload}
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    # Article titles/text are Japanese/Hungarian; force UTF-8 on stdout so
    # non-ASCII log lines don't crash on Windows' default cp1252 console.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())

    # Quiet noisy third-party loggers unless we're debugging: cap them at
    # WARNING normally, but let DEBUG through when that's what was asked for.
    noisy_level = root.level if root.level <= logging.DEBUG else logging.WARNING
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(noisy_level)
