# Architecture

Local-Language Financial News Pipeline (V0). This document explains the system as built, the reasoning behind each decision, and what's explicitly deferred to production. See [`plan.md`](plan.md) for the original design-time reasoning this was built from — this document reflects what actually shipped, including a few places where reality (mostly: Google) disagreed with the plan.

## 1. Overall architecture

Three services, split along **lifecycle boundaries** rather than pipeline stages, sharing one SQLite database file on a volume:

```mermaid
flowchart TB
    subgraph external["External services"]
        GNEWS["Google News RSS<br/>+ batchexecute RPC"]
        OPENAI["OpenAI API<br/>(embeddings + chat)"]
    end

    CFG["config.yaml<br/>(queries, thresholds, model ids)"]

    subgraph containers["docker-compose / podman-compose"]
        SCHED["scheduler<br/>(alpine + cron + curl)"]

        subgraph workerbox["worker (sole DB writer)"]
            direction TB
            DISC["1. discover_query<br/>RSS fetch + resolve + canonicalize"]
            CLAIM["2. claim_article<br/>exact dedup via DB UNIQUE constraint"]
            QUEUE["3. bounded asyncio queue<br/>(max_concurrent_articles workers)"]
            EXTRACT["4. extract<br/>fetch + trafilatura, retry-then-drop"]
            EMBED["5. embed<br/>OpenAI embeddings, cached"]
            DEDUP["6. dedup<br/>content-hash + near-dup cosine"]
            SCORE["7. score<br/>LangGraph: relevance + sentiment"]
            MERGE["8. ensemble merge<br/>pure Python, no I/O"]
            PERSIST["9. persist"]

            DISC --> CLAIM --> QUEUE
            QUEUE --> EXTRACT --> EMBED --> DEDUP --> SCORE --> MERGE --> PERSIST
        end

        DB[("SQLite (WAL)<br/>queries / runs / articles<br/>scores / embeddings / events")]

        API["api (read-only)<br/>FastAPI"]
    end

    CONSUMER["External consumers"]

    CFG -.-> workerbox
    CFG -.-> API
    SCHED -- "POST /runs" --> workerbox
    DISC <-- "RSS + redirect resolve" --> GNEWS
    EMBED <--> OPENAI
    SCORE <--> OPENAI
    PERSIST --> DB
    DB --> API
    API -- "REST" --> CONSUMER
```

| Service | Responsibility | Why it's separate |
|---|---|---|
| `scheduler` | cron; fires the daily run over HTTP | Time-triggered and stateless. A worker restart must not skip or double-fire a run; swappable for Airflow/K8s CronJob without touching the worker |
| `worker` | discovery → extraction → dedup → scoring → persist. Owns the queue and retry logic. **Sole DB writer** | Long-running batch job with bursty CPU/IO and an OpenAI key; scaled/restarted independently of the read path |
| `api` | read-only query surface. **Only container with a published port** | Must stay responsive regardless of pipeline load; has no write path and no OpenAI key — a clean security boundary |

Discovery, extraction, dedup, and scoring deliberately stay **inside** `worker` rather than becoming their own services: they share the in-process queue and the embeddings computed mid-pipeline, so splitting them would replace in-memory handoffs with network hops for zero added capability at this scale. Under a real queue (Kafka/SQS) they'd become independent consumers — see [§10](#10-production-improvements).

## 2. Data flow

For each enabled query in `config.yaml`, per run:

1. **Discover** — build a Google News RSS search URL (`hl`/`gl`/`ceid` per query's country/language, `when:{N}h` for the recency window), fetch, parse up to `max_articles_per_query` entries.
2. **Resolve + canonicalize** — Google News RSS links are redirect wrappers, not publisher URLs (see [§6](#6-error-handling--reliability)). Once resolved, the URL is canonicalized (tracking params stripped, trailing slash/case normalized) and hashed.
3. **Exact dedup** — the resolved+canonicalized URL is claimed via an `INSERT` against `articles(query_id, url_hash)`, which has a `UNIQUE` constraint. A conflict *is* the duplicate check — no separate lookup needed, and it's `query`-scoped (not run-scoped) so the 48h recency-window overlap between daily runs doesn't produce repeat rows.
4. **Extract** — fetch the article HTML (retry-then-drop: transient failures like timeouts/5xx/429 retry with backoff, permanent ones like 404/403 fail fast) and run it through `trafilatura` for main-text extraction plus title/publisher/date metadata. Articles below `min_text_chars` are dropped (thin pages, paywall stubs).
5. **Embed** — the article text is embedded once (head+tail truncated to a fixed character budget to stay under the embedding model's context window) and persisted.
6. **Near-dup dedup** — the new embedding is compared via cosine similarity against every other embedding already stored for this *query* (across all runs, not just this one — same rationale as exact dedup), reusing vectors already paid for. Above `near_duplicate_threshold`, the article is marked a duplicate instead of scored.
7. **Score** — one LLM call (via a LangGraph graph, see [§7](#7-relevance-pipeline)/[§8](#8-sentiment-pipeline)) returns both a relevance judgment and a sentiment judgment in one structured-output response.
8. **Ensemble merge** — pure, deterministic Python (no I/O) combines the cosine and LLM signals into final relevance and sentiment scores.
9. **Persist** — scores are written; the article is now visible via the API.

Steps 4–9 run per-article inside a **bounded asyncio queue** (plan.md's "in-process asyncio queue" decision): a fixed pool of worker coroutines drains a pre-populated queue, so at most `runtime.max_concurrent_articles` articles are in flight at once. A failure at any step is caught, the article's DB row is left in a correct terminal state (`dropped` / `duplicate` / `failed`), and processing continues — one article's failure never aborts the batch, and one query's total failure (e.g. Google unreachable) never aborts the other queries in the run.

## 3. Scheduling approach

A dedicated `scheduler` container: Alpine + busybox `cron` + `curl`, no Python, no pipeline logic, no credentials — just a trigger and a URL. `CRON_SCHEDULE` is configurable (default `0 6 * * *`); the entrypoint renders it into the container's crontab at startup and persists the container's environment to a file the cron job sources, since `crond` otherwise runs jobs in a near-empty environment.

This was live-tested end to end (not just read as shell script logic): built the real image, ran it against a mock worker with a fast cron schedule, and confirmed cron fires exactly on schedule, correctly logs and survives a POST failure when the worker is unavailable, and correctly logs the worker's JSON response on success.

Decoupling the trigger from the execution this way means a worker restart mid-run doesn't cause a missed or duplicated fire, and the scheduler is trivially swappable for Airflow, a Kubernetes CronJob, or a managed scheduler without touching worker code.

## 4. Storage design

SQLite in WAL mode, as a file on a shared volume — no database *container*. WAL mode lets the worker (writer) and api (reader) hit the file concurrently without blocking each other. The worker/api split is enforced at the **application level**: the api module simply never calls a write method on the repository, not by an OS-level read-only file handle (a read-only SQLite connection against a live WAL writer has its own sharp edges around `-wal`/`-shm` file permissions that weren't worth fighting for a V0).

Schema (`app/db/schema.sql`):

| Table | Purpose |
|---|---|
| `queries` | Config's queries, upserted at run time (gives them a stable id for FKs) |
| `runs` | One row per pipeline run: status, timing, counters |
| `articles` | One row per discovered URL; `UNIQUE(query_id, url_hash)` is the exact-dedup mechanism |
| `scores` | Relevance/sentiment, both raw and blended sub-scores, model ids used |
| `embeddings` | Article vectors as BLOBs, keyed by `(article_id)`, tagged with `model_id` |
| `events` | Append-only audit trail: every retry, drop, and dedup decision, correlated by `run_id`/`query_id`/`article_id` |

**Why SQLite BLOBs for vectors, not a vector store.** This was explicitly reconsidered mid-build. At V0 scale (tens of vectors per query, not millions), brute-force cosine similarity over rows pulled from SQLite is instant — there's no benefit from ANN indexing here, and the two actual operations needed (one pairwise query↔article comparison for relevance, one max-similarity-against-a-growing-pool scan for dedup) don't need a retrieval/search abstraction at all. A `langchain_core.InMemoryVectorStore` was considered and rejected: it has no API for injecting precomputed embeddings (it always recomputes via its own `Embeddings` object), which would mean paying for every embedding twice and risking the two copies drifting apart (different truncation behavior). It also doesn't persist, which would silently reintroduce a real bug this build hit and fixed: near-dup detection must see across daily runs (the 48h recency window deliberately overlaps them so a story reposted under a new URL is still caught), and would be invisible to the read-only `api` service entirely, breaking the worker/api split. The production path — **pgvector** — is deliberately the same database gaining a vector column and an ANN index, not a second system to keep in sync; see [§10](#10-production-improvements).

## 5. Relevance pipeline

```
cos       = cosine(embed(query), embed(article_text))
cos_norm  = rescale(cos, floor=0.25, ceiling=0.70)      # → [0, 1]
llm_rel   = LLM relevance judgment                       # structured output, 0.0–1.0
relevance = weights.cosine · cos_norm + weights.llm · llm_rel   # default 0.35 / 0.65
```

Two independent signals, blended: cosine is cheap and deterministic but only measures topical overlap — it can't tell a substantive article from a passing mention, or handle negation. The LLM is asked explicitly to judge whether the article is *genuinely about* the query's subject, not just whether keywords appear.

The floor/ceiling rescale constants were **empirically calibrated**, not guessed: live query-vs-article-text cosine similarities were measured directly (not sentence-vs-sentence, which reads much higher) — unrelated/tangential content clustered around 0.25–0.40, clearly relevant content around 0.59–0.69. This is a small sample and a documented limitation ([§11](#11-known-limitations)), not a scientifically robust calibration.

Both sub-scores (`relevance_cosine`, `relevance_llm`) are persisted alongside the blend, so the weighting can be re-tuned by re-querying stored data — no need to re-run the pipeline or re-call the LLM.

## 6. Sentiment pipeline

```
llm_sent  = LLM sentiment toward the query's subject, −1.0 … +1.0
sentiment = llm_sent · relevance_final          # confidence-weighted by relevance
label     = Positive  if sentiment >  +0.15
            Negative  if sentiment <  −0.15
            Neutral   otherwise
```

The prompt is explicit that sentiment must be judged *with respect to the query's subject*, not the article's overall tone: a central bank rate hike is typically good news for savers/the currency and bad news for borrowers, so the same article can be positive or negative depending what's being asked about. Damping by `relevance_final` means a tangentially-related article (low relevance) can't inject a confident sentiment signal into the result — verified live: an irrelevant query scored `relevance_final=0.0` and `sentiment_final=0.0` even when the LLM's raw sentiment judgment was non-zero for unrelated reasons.

Relevance and sentiment come from **one LLM call**, not two — the assignment's own data flow groups "LLM relevance + sentiment" as a single step, and splitting it would double the API cost/latency per article for no accuracy benefit. The blend/damping math runs afterward as pure Python, not as part of the LLM call.

## 7. Why LangGraph

The relevance+sentiment call is a single-node `StateGraph`, not a bare chat completion. It earns that structure two ways: LangGraph's node-level `RetryPolicy` gives backoff-on-transient-failure for the LLM call for free, and the graph shape is the natural place to hang a future stage (e.g. translation, fact-checking) without restructuring the caller. The ensemble merge is deliberately *not* a graph node — it's pure, deterministic, I/O-free math, and belongs in plain Python where it's trivially unit-testable.

## 8. Error handling & reliability

| Failure mode | Handling |
|---|---|
| Google redirect resolution breaks | Three-tier fallback: follow HTTP redirect → Google's `batchexecute` RPC (reverse-engineered; Google changed the mechanism once *during this build* — see [§11](#11-known-limitations)) → base64 plaintext scan. Exhausting all three logs and skips just that one article. |
| Google rate-limiting / soft blocks | Shared `RateLimiter` (1 req/sec default + jitter) across all discovery+resolution requests in a run; browser-like headers. |
| Transient fetch failure (timeout, 5xx, 429) | Retried with exponential backoff (tenacity), `max_retries` config-driven. |
| Permanent fetch failure (404, 403/paywall) | Fails immediately — no point retrying a page that isn't coming back. |
| Thin/boilerplate extraction | `min_text_chars` floor; below it, dropped rather than stored as a near-empty "article." |
| Any unexpected exception per-article | Caught once, article marked `failed`, run continues — verified by tests that inject failures at each pipeline stage. |
| One query's discovery totally fails | Caught at the run level; other queries still process. Run status is `FAILED` only if *every* query failed; a partial success is still `COMPLETED`. |
| Bad model ID in config | Validated at worker startup (one cheap embeddings + chat call) — fails fast with a clear error instead of 404ing mid-run, hours into a batch. |
| Cross-model embedding dimension mismatch | Near-dup embedding pool is scoped by `model_id`, so changing the configured embedding model mid-project can't crash cosine similarity on old vectors. |

Every retry, drop, and dedup decision is also written to the `events` table (`stage`, `level`, `message`, structured `payload`, correlated by run/query/article id) — a full audit trail queryable via `GET /runs/{id}/events`, independent of container log retention.

## 9. Logging strategy

Structured JSON-lines to stdout (one object per line: `ts`, `level`, `logger`, `message`, plus whatever correlation fields the call site attaches via `extra=` — typically `run_id`/`query_id`/`article_id`/`stage`). No log files to manage; any aggregator can ingest it without a custom parser. UTF-8 is forced on stdout explicitly, because Japanese/Hungarian article titles in log lines crash on Windows' default console codepage otherwise. Third-party loggers (httpx, openai) are capped at `WARNING` unless the configured level is `DEBUG`.

## 10. Production improvements

- **pgvector** (or a dedicated vector store) replacing SQLite BLOBs for embeddings, once per-query vector counts genuinely justify ANN indexing, or cross-query semantic search becomes a real feature (today's dedup/relevance is deliberately query-scoped).
- **Postgres** replacing SQLite generally, enabling true concurrent writers and removing the WAL-mode reader/writer coordination entirely.
- **Kafka / SQS / Pub-Sub** with dead-letter topics replacing the in-process asyncio queue, letting discovery/extraction/scoring scale out as independent consumers.
- **S3** (or equivalent) for raw HTML and full article text, with the DB holding metadata and pointers only.
- Incremental crawling with per-source watermarks instead of a flat recency window; response caching to avoid re-fetching unchanged articles.
- Prometheus metrics + tracing per stage; circuit breakers per publisher domain.
- CI/CD gating image builds on the test suite; secrets via a vault instead of `.env`.
- A larger, more rigorous calibration sample for the cosine floor/ceiling constants (today: a handful of live query/article pairs).

## 11. Known limitations

- **Google's redirect-resolution mechanism is reverse-engineered and undocumented.** It already changed once during this build (see git history / this doc's §8) — the current `batchexecute` RPC approach could break again without notice. Mitigated by a three-tier fallback and per-article failure isolation, not eliminated.
- **No cross-query semantic search.** Dedup and relevance are scoped to one query at a time, by design (see [§4](#4-storage-design)); finding "articles like X across all queries" isn't supported today.
- **SQLite is single-writer and does brute-force cosine at read time.** Fine at V0 scale (tens of vectors/query); would need pgvector/a dedicated vector store at real scale.
- **No pagination cursor** beyond `limit`/`offset` — fine for V0 volumes, not stable under concurrent inserts at larger scale.
- **No auth on the API.** Appropriate for local/demo use only.
- **No metrics/tracing**, only structured logs and the `events` table.
- **No translation layer.** Relevance/sentiment quality for non-English text depends entirely on the underlying embedding/chat models' multilingual capability — not independently validated beyond the live JA/HU testing done here.
- **Paywalled or thin-content publishers** (Nikkei and similar) often fail extraction or get dropped by the `min_text_chars` floor, so effective per-query article counts can land below the raw discovery count. This is reported honestly (`dropped` counter) rather than padded.
- **Cosine floor/ceiling calibration is empirical, not rigorous** — based on a handful of live query/article pairs, not a proper held-out evaluation set.
- **Batch/run boundaries assume roughly one run per day.** Nothing prevents overlapping concurrent runs from being triggered (e.g. a manual `POST /runs` while the scheduler's own run is in flight); they'd interleave writes correctly (SQLite serializes them) but counters/events would interleave across two `run_id`s in a way that's confusing to read, not incorrect.

## 12. Assumptions

- "Local-language financial news" is adequately served by Google News RSS's per-country/language search (`hl`/`gl`/`ceid`), without dedicated per-publisher integrations.
- Two non-English languages (Japanese, Hungarian) satisfy the assignment's "at least two" requirement; both are the assignment's own example languages.
- No translation stage: the embedding and chat models used (`text-embedding-3-small`, `gpt-4o-mini` by default, both config-driven) are assumed sufficiently multilingual to embed, judge relevance, and judge sentiment natively in-language — validated live, not just assumed (cross-lingual cosine similarity and JA/HU scoring both checked against real articles during development).
- A 48-hour recency window with daily runs is an intentional overlap, trading a small amount of redundant discovery work for resilience against a missed run — not a requirement from the assignment.
- Articles are stored regardless of relevance score (`relevance_min_store` is a query-time API default, not a storage-time filter) — matches the plan's own resolution of "store everything, filter at query time" over discarding low-relevance articles outright.
- The worker/api "read-only" boundary is an application-level discipline (code review + test coverage), not an OS-enforced one.
