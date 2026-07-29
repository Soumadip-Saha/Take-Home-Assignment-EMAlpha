"""Config loading: .env for secrets/paths, config.yaml for pipeline behavior.

Two layers on purpose: Settings (env) holds things that differ per-deployment
and must never land in git (API keys, file paths); PipelineConfig (yaml) holds
tunable pipeline behavior that's safe to version and diff.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    config_path: str = Field(default="config.yaml", alias="CONFIG_PATH")
    db_path: str = Field(default="data/pipeline.db", alias="DB_PATH")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


class QueryConfig(BaseModel):
    query: str
    country: str
    language: str
    enabled: bool = True


class DiscoveryConfig(BaseModel):
    max_articles_per_query: int = 20
    recency_hours: int = 48
    rate_limit_per_sec: float = 1.0


class ExtractionConfig(BaseModel):
    max_retries: int = 3
    backoff_base_sec: float = 2.0
    timeout_sec: float = 20.0
    min_text_chars: int = 250


class DedupConfig(BaseModel):
    near_duplicate_threshold: float = 0.92


class RelevanceWeights(BaseModel):
    cosine: float = 0.35
    llm: float = 0.65

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> "RelevanceWeights":
        # model_validator(mode="after") always runs, unlike a field_validator
        # on a single field -- which pydantic skips when that field is left
        # at its default, letting an override of just one weight slip through.
        if abs((self.cosine + self.llm) - 1.0) > 1e-6:
            raise ValueError(f"relevance_weights must sum to 1.0, got cosine={self.cosine} llm={self.llm}")
        return self


class ScoringConfig(BaseModel):
    relevance_weights: RelevanceWeights = RelevanceWeights()
    relevance_min_store: float = 0.0
    sentiment_neutral_band: float = 0.15


class ModelsConfig(BaseModel):
    chat: str
    embedding: str
    validate_on_startup: bool = True


class RuntimeConfig(BaseModel):
    max_concurrent_articles: int = 8


class PipelineConfig(BaseModel):
    queries: list[QueryConfig]
    discovery: DiscoveryConfig = DiscoveryConfig()
    extraction: ExtractionConfig = ExtractionConfig()
    dedup: DedupConfig = DedupConfig()
    scoring: ScoringConfig = ScoringConfig()
    models: ModelsConfig
    runtime: RuntimeConfig = RuntimeConfig()


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PipelineConfig.model_validate(raw)


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]


@lru_cache
def get_pipeline_config() -> PipelineConfig:
    return load_pipeline_config(get_settings().config_path)
