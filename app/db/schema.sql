-- SQLite schema. Runs under WAL mode (set by database.py at connect time) so
-- the worker (sole writer) and the api (reader) can operate concurrently.
-- All timestamps are ISO-8601 UTC strings; SQLite has no native datetime type.

CREATE TABLE IF NOT EXISTS queries (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    query       TEXT NOT NULL,
    country     TEXT NOT NULL,
    language    TEXT NOT NULL,
    enabled     INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL,
    UNIQUE (query, country, language)
);

CREATE TABLE IF NOT EXISTS runs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at           TEXT NOT NULL,
    finished_at          TEXT,
    status               TEXT NOT NULL DEFAULT 'running', -- running | completed | failed
    queries_total        INTEGER NOT NULL DEFAULT 0,
    articles_discovered  INTEGER NOT NULL DEFAULT 0,
    articles_stored      INTEGER NOT NULL DEFAULT 0,
    articles_dropped     INTEGER NOT NULL DEFAULT 0,
    articles_duplicate   INTEGER NOT NULL DEFAULT 0,
    error_message        TEXT
);

-- (query_id, url_hash) uniqueness is the exact-dedup mechanism: it protects
-- both within a run (two feed entries resolving to the same article) and
-- across runs (the 48h recency window deliberately overlaps daily runs).
CREATE TABLE IF NOT EXISTS articles (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id             INTEGER NOT NULL REFERENCES runs(id),
    query_id           INTEGER NOT NULL REFERENCES queries(id),
    url_canonical      TEXT NOT NULL,
    url_hash           TEXT NOT NULL,
    content_hash       TEXT,
    title              TEXT,
    publisher          TEXT,
    published_at       TEXT,
    language            TEXT,
    text               TEXT,
    extraction_status  TEXT NOT NULL DEFAULT 'pending', -- pending|ok|failed|dropped|duplicate
    duplicate_of       INTEGER REFERENCES articles(id),
    created_at         TEXT NOT NULL,
    UNIQUE (query_id, url_hash)
);

CREATE INDEX IF NOT EXISTS idx_articles_query ON articles(query_id);
CREATE INDEX IF NOT EXISTS idx_articles_run ON articles(run_id);
CREATE INDEX IF NOT EXISTS idx_articles_content_hash ON articles(query_id, content_hash);
-- Backs the api service's hot-path ORDER BY (list_articles); without it,
-- every /articles call forces a full sort as the table grows across runs.
CREATE INDEX IF NOT EXISTS idx_articles_published_at ON articles(published_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS scores (
    article_id         INTEGER PRIMARY KEY REFERENCES articles(id),
    relevance_cosine   REAL,
    relevance_llm      REAL,
    relevance_final    REAL,
    sentiment_llm      REAL,
    sentiment_final    REAL,
    label              TEXT, -- Positive | Neutral | Negative
    model_chat         TEXT,
    model_embedding    TEXT,
    created_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    article_id  INTEGER PRIMARY KEY REFERENCES articles(id),
    vector      BLOB NOT NULL,
    dim         INTEGER NOT NULL,
    model_id    TEXT NOT NULL
);

-- The audit trail a message queue would otherwise give us: every retry,
-- drop, and dedup decision, so a run is reconstructable after the fact.
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER REFERENCES runs(id),
    query_id   INTEGER REFERENCES queries(id),
    article_id INTEGER REFERENCES articles(id),
    stage      TEXT NOT NULL,
    level      TEXT NOT NULL, -- info | warning | error
    message    TEXT NOT NULL,
    payload    TEXT,
    ts         TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_events_article ON events(article_id);
