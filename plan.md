# Local-Language Financial News Pipeline (V0) — Development Plan

> Working document. Phase-by-phase build order, locked decisions, and open questions.
> Budget: **6–8 hours**. Anything marked `[STRETCH]` is cut first if time runs out.

---

## 1. Locked Decisions

| Area | Decision | Rationale |
|---|---|---|
| Discovery | Google News RSS (`news.google.com/rss/search`) | Free, no API key, per-country/language via `hl`/`gl`/`ceid`, naturally surfaces local-language sources |
| Recency window | Last **48 hours** (`when:2d` in query) | Daily cadence with overlap so a missed run doesn't lose a day |
| Volume | **20 articles/query** at raw discovery | Top of the assignment's 10–20 range; dedup/failures reduce the final count |
| Languages | **Japanese (ja/JP)** + **Hungarian (hu/HU)** | Assignment's own examples; both well-supported by multilingual embeddings and the chat model |
| Translation | **None.** Score natively in-language | Embedding + chat models are multilingual; translation adds a lossy stage and cost |
| Relevance | **Ensemble**: cosine(query, article) ⊕ LLM relevance score | Two independent signals; cosine is cheap/deterministic, LLM handles semantics and negation |
| Sentiment | **LLM** score, confidence-weighted by relevance | Sentiment must be *toward the query*, which cosine cannot express — see §4 |
| Dedup | Exact via URL/content hash + near-dup via cached embeddings, **scoped within a query** | Reuses embeddings already computed for relevance → zero extra API cost |
| Extraction failure | **Retry N times (configurable), then drop** | Keeps stored data clean; retry count lives in config |
| Queue | **In-process asyncio queue + tenacity retry** | Fits the time budget. Kafka/managed queue documented as the production upgrade |
| Storage | **SQLite** (WAL mode), single writer | No server process needed; Postgres + S3 documented as the production path |
| Output | **FastAPI REST**, single exposed port | Assignment allows either; API is the stronger deliverable |
| Services | **3** app services + shared volume | See §3 |
| Scheduling | **cron in a dedicated container**, POSTs to worker | Decouples trigger from execution |
| LLM/embeddings | OpenAI via **LangGraph**, model IDs **config-driven with startup validation** | Fails fast with a clear message rather than 404-ing mid-run |

### Corrections to earlier assumptions
- **Google News RSS needs no API key or account.** It is an open endpoint. There is no signup step. The trade-off is no SLA and no official quota — our own rate limiting and backoff are the only protection.
- **RSS links are Google redirect URLs** (`news.google.com/rss/articles/CBMi…`), not publisher URLs. They must be resolved (follow the 302 / decode the payload) before fetching. This is the most failure-prone stage in the pipeline.
- **RSS gives only title + snippet + publisher.** Full text requires a separate fetch + extraction stage.
- **SQLite is embedded, not a server** — it gets no container of its own, just a shared Docker volume. Only the worker writes; the API reads. WAL mode makes that safe.

---

## 2. Data Flow

```
config.yaml (queries)
        │
   [scheduler]  cron, daily ──HTTP──▶ [worker] POST /runs
                                          │
                                          ▼
                          ┌───────────────────────────────┐
                          │  per query (isolated)         │
                          │  1. RSS discover (≤20)        │
                          │  2. resolve + canonicalize URL│
                          │  3. exact dedup (hash)        │
                          │  4. fetch + extract text      │◀── retry ×N, then drop
                          │  5. embed (cached)            │
                          │  6. near-dup dedup (cosine)   │
                          │  7. LLM relevance + sentiment │
                          │  8. ensemble merge            │
                          │  9. persist                   │
                          └───────────────────────────────┘
                                          │
                                     SQLite (volume)
                                          │
                                    [api] read-only ──▶ external consumers
```

Steps 2–9 run concurrently across articles via a bounded asyncio queue. A failure at any step is caught, logged as an event, and removes only that article from the run.

---

## 3. Service Split (and why not more)

Three services, split along **lifecycle boundaries** rather than along pipeline stages:

| Service | Responsibility | Why it's separate |
|---|---|---|
| `scheduler` | cron; fires the daily run over HTTP | Time-triggered and stateless. Swappable for Airflow / K8s CronJob without touching the worker. A worker restart must not skip or double-fire a run |
| `worker` | discovery → extraction → dedup → scoring → persist. Owns the queue and retry logic. **Sole DB writer** | Long-running batch job with bursty CPU/IO and an OpenAI key. Restarted and scaled on a different axis from the read path |
| `api` | read-only query surface. **Only container with a published port** | Must stay responsive regardless of pipeline load; has no credentials and no write access — a clean security boundary |

**Deliberately not split:** discovery, extraction, dedup, and scoring stay inside `worker`. They share the in-process queue and the cached embeddings; splitting them into containers would replace in-memory handoffs with HTTP hops, force embeddings over the wire or a re-computation, and add failure modes without adding capability. Under Kafka they *would* become independent consumers — noted in the architecture doc as the scale-out path.

**No DB container** — SQLite is a file on a shared volume.

---

## 4. Scoring Design

**Relevance** — blend of two independent signals:
```
cos      = cosine(embed(query), embed(article_text))
cos_norm = rescale(cos)                  # empirical floor/ceiling → [0,1]
llm_rel  = LLM relevance score           # structured output, 0.0–1.0
relevance = w_cos · cos_norm + w_llm · llm_rel      # weights in config, default 0.35 / 0.65
```
Cosine alone rewards topical overlap but misses whether the article is genuinely *about* the query; the LLM catches passing mentions and negation. Both sub-scores are persisted so the blend can be re-tuned without re-running the pipeline.

**Sentiment** — LLM produces the direction, relevance supplies the confidence:
```
llm_sent  = LLM sentiment toward the query, −1.0 … +1.0
sentiment = llm_sent · damp(relevance)   # damp() → 1.0 at high relevance, → 0 at low
label     = Positive if sentiment >  +t
            Negative if sentiment <  −t
            Neutral  otherwise           # t configurable, default 0.15
```
The prompt asks explicitly for sentiment *with respect to the query entity*, not article tone — e.g. an article reporting a rate hike positively for savers is negative for a borrower-focused query. Damping by relevance prevents a tangentially-related article from injecting a confident sentiment signal into the aggregate.

> **Confirm:** this is my reading of "get the cosine similarity with the query, do sentiment on content with the LLM, then merge both scores" — cosine feeds relevance, and relevance then weights the LLM's sentiment. If you meant cosine to enter the sentiment number more directly, say so and I'll rework §4.

---

## 5. Config Surface (`config.yaml`)

```yaml
queries:
  - { query: "日本銀行 金融政策", country: JP, language: ja }
  - { query: "Magyar Nemzeti Bank", country: HU, language: hu }

discovery:
  max_articles_per_query: 20
  recency_hours: 48
  rate_limit_per_sec: 1.0

extraction:
  max_retries: 3            # retry-then-drop
  backoff_base_sec: 2
  timeout_sec: 20
  min_text_chars: 250

dedup:
  near_duplicate_threshold: 0.92

scoring:
  relevance_weights: { cosine: 0.35, llm: 0.65 }
  relevance_min_store: 0.0
  sentiment_neutral_band: 0.15

models:
  chat: "<set-your-model-id>"
  embedding: "<set-your-embedding-model-id>"
  validate_on_startup: true

runtime:
  max_concurrent_articles: 8
```

---

## 6. Storage Schema

- `queries` — id, query, country, language, enabled
- `runs` — id, started_at, finished_at, status, counters
- `articles` — id, run_id, query_id, url_canonical, url_hash, content_hash, title, publisher, published_at, language, text, extraction_status, duplicate_of
- `scores` — article_id, relevance_cosine, relevance_llm, relevance_final, sentiment_llm, sentiment_final, label, model_ids, created_at
- `embeddings` — article_id, vector (blob), model_id
- `events` — run_id, query_id, article_id, stage, level, message, payload, ts

`events` is the audit trail that a queue would otherwise give us: every retry, drop, and dedup decision is recorded, so a run is fully reconstructable after the fact.

---

## 7. Phases

| # | Phase | Est. | Tasks |
|---|---|---|---|
| 0 | Scaffold: layout, config loader, logging, Docker skeleton | 45m | #1 |
| 1 | Storage: schema, WAL, repository | 30m | #2 |
| 2 | Discovery: RSS fetch, URL resolution, canonicalization, rate limit | 60m | #3 |
| 3 | Extraction: fetch, trafilatura, retry-then-drop, lang check | 45m | #4 |
| 4 | Embeddings + dedup: cached vectors, exact + near-dup | 45m | #5, #6 |
| 5 | Scoring: LangGraph graph, ensemble merge, structured output | 75m | #7 |
| 6 | Worker: queue, concurrency, error isolation, run summary | 45m | #8 |
| 7 | API: endpoints matching the assignment's output shape | 40m | #9 |
| 8 | Scheduler: cron container | 20m | #10 |
| 9 | Tests: core logic, OpenAI mocked | 50m | #11 |
| 10 | Docs: README, ARCHITECTURE.md, Mermaid diagram, samples | 60m | #12 |
| 11 | End-to-end verification against live queries | 30m | #13 |

**≈ 8h.** If it runs long, cut in this order: scheduler container (document cron instead) → `[STRETCH]` API filters beyond the basics → `[STRETCH]` `/runs` endpoints.

---

## 8. Known Risks

1. **Google URL resolution breaking.** Google has changed the encoding before. Mitigation: resolve by following the redirect (robust) with inline decode as fallback, and fixture-based tests so a break is obvious.
2. **Japanese publisher paywalls.** Nikkei and similar will block extraction. Retry-then-drop means JP article counts may land below 20. Mitigation: over-fetch at discovery; report realistic counts rather than padding.
3. **Rate limiting / soft blocks from Google News.** Mitigation: 1 req/sec default, jitter, browser-like headers, exponential backoff.
4. **Embedding truncation.** Long articles exceed the context window. Mitigation: head+tail truncation at a configured character budget, documented as a limitation.
5. **Model ID uncertainty.** Startup validation converts a mid-run 404 into an immediate, readable failure.

---

## 9. Production Improvements (for the architecture doc)

Kafka or a managed queue (SQS/Pub/Sub) with dead-letter topics replacing the in-process queue · independent scale-out of discovery/extraction/scoring consumers · Postgres replacing SQLite · **S3 (or equivalent object storage) for raw HTML and full article text**, with the DB holding only metadata and pointers · pgvector or a dedicated vector store for cross-query dedup and semantic search · incremental crawling with per-source watermarks · response caching to avoid re-fetching unchanged articles · Prometheus metrics + tracing on every stage · circuit breakers per publisher domain · CI/CD with the test suite gating image builds · secrets via a vault rather than `.env`.

---

## 10. Open Questions

1. §4 sentiment/relevance merge — confirm the interpretation above.
2. Exact OpenAI chat + embedding model IDs available on your key (config placeholders until then).
3. Should articles scoring below a relevance floor be **stored and flagged**, or **discarded**? Plan currently stores everything (`relevance_min_store: 0.0`) so the filter can move to query time.
