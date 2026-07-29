# Local-Language Financial News Pipeline (V0)

Runs daily for a configurable list of search queries: discovers recent local-language news via Google News RSS, extracts full article text, scores relevance and sentiment toward each query using an embedding + LLM ensemble, deduplicates, and exposes the results through a REST API.

Full design rationale, data flow, and known limitations: **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## Services

| Service | Role |
|---|---|
| `scheduler` | Fires a daily run (cron) by POSTing to the worker. No pipeline logic. |
| `worker` | Runs the pipeline: discover → extract → dedup → score → persist. Sole database writer. |
| `api` | Read-only REST API over the results. The only service with a published port (`8000`). |

## Setup

### Prerequisites

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- Docker or Podman + Compose, for the containerized path
- An OpenAI API key

### 1. Configure secrets

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY
```

`.env` is gitignored — never commit it. `config.yaml` at the repo root holds everything else (queries, discovery/extraction/scoring thresholds, model ids) and is safe to version.

### 2. Run locally (no containers)

```bash
uv sync                       # installs deps + dev deps into .venv
uv run uvicorn app.worker.main:app --port 8001   # in one terminal
uv run uvicorn app.api.main:app --port 8000      # in another
```

Trigger a run manually:

```bash
curl -X POST http://localhost:8001/runs
```

Then query the results:

```bash
curl http://localhost:8000/articles?query=日本銀行%20金融政策
```

### 3. Run via containers

```bash
podman compose up --build     # or: docker compose up --build
```

This builds and starts all three services on a shared network and volume. `api` publishes port `8000`; `worker` and `scheduler` are internal-only. The scheduler fires daily at `0 6 * * *` UTC by default (override via `CRON_SCHEDULE` in `docker-compose.yml`); to trigger a run immediately for testing, `POST` to the worker directly from inside the compose network or temporarily set `CRON_SCHEDULE` to something like `* * * * *`.

## Configuration

`config.yaml` is the live example configuration — two queries (Japanese: Bank of Japan monetary policy; Hungarian: Magyar Nemzeti Bank), matching the assignment's own examples. Key knobs:

```yaml
queries:
  - { query: "日本銀行 金融政策", country: JP, language: ja }
  - { query: "Magyar Nemzeti Bank", country: HU, language: hu }

discovery:
  max_articles_per_query: 20
  recency_hours: 48

scoring:
  relevance_weights: { cosine: 0.35, llm: 0.65 }
  sentiment_neutral_band: 0.15

models:
  chat: "gpt-4o-mini"
  embedding: "text-embedding-3-small"
  validate_on_startup: true
```

See [ARCHITECTURE.md §5–6](ARCHITECTURE.md#5-relevance-pipeline) for what each scoring knob controls.

## API

| Endpoint | Description |
|---|---|
| `GET /articles` | Scored articles. Filters: `query`, `language`, `label` (Positive/Neutral/Negative), `min_relevance`, `limit`, `offset`. |
| `GET /queries` | Configured queries. |
| `GET /runs` | Recent pipeline runs with counters. |
| `GET /runs/{id}` | Single run detail. |
| `GET /runs/{id}/events` | Audit trail for a run (every retry/drop/dedup decision). |
| `GET /health` | Liveness check. |

Sample output (real, captured from a live run against both configured queries): **[samples/sample_output.json](samples/sample_output.json)**.

```json
{
  "query": "日本銀行 金融政策",
  "article": {
    "title": "円安進行で日銀会合に注目 暗号資産市場は円キャリー巻き戻し警戒",
    "publisher": "DigitalToday",
    "url": "https://www.digitaltoday.co.kr/jp/view/86635/...",
    "published_at": "2026-07-29T00:00:00+00:00",
    "language": "ja"
  },
  "relevance": { "score": 0.839, "cosine": 0.493, "llm": 1.0 },
  "sentiment": { "label": "Positive", "score": 0.419, "llm": 0.5 }
}
```

`relevance.cosine`/`.llm` and `sentiment.llm` are additive transparency fields beyond the assignment's example shape — the underlying sub-scores behind the blended `relevance.score`/`sentiment.score`.

## Tests

```bash
uv run pytest                                    # full suite
uv run pytest --cov=app --cov-report=term-missing  # with coverage
```

137 tests, 100% statement coverage. All OpenAI/LLM calls are mocked in tests; nothing hits the network except a handful of scripts used during development to validate live behavior (not part of the test suite).

## Known limitations

Summarized here; full list with context in [ARCHITECTURE.md §11](ARCHITECTURE.md#11-known-limitations).

- Google's redirect-resolution mechanism is reverse-engineered and undocumented — it changed once during this build and could change again.
- SQLite is single-writer with brute-force (not ANN-indexed) similarity search — fine at V0 scale, documented production upgrade path (pgvector) in ARCHITECTURE.md.
- No authentication on the API; no metrics/tracing beyond structured logs and the `events` audit table.
- Cosine relevance calibration constants are empirically set from a small live sample, not a rigorous evaluation set.
