from __future__ import annotations

import pytest

from app.config.settings import PipelineConfig, RelevanceWeights, load_pipeline_config


def test_relevance_weights_raises_when_they_dont_sum_to_one():
    with pytest.raises(ValueError, match="must sum to 1.0"):
        RelevanceWeights(cosine=0.9, llm=0.9)


def test_load_pipeline_config_raises_clear_error_for_missing_file(tmp_path):
    missing = tmp_path / "does-not-exist.yaml"
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_pipeline_config(missing)


def test_load_pipeline_config_parses_valid_yaml(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
queries:
  - query: "test query"
    country: US
    language: en
models:
  chat: "gpt-4o-mini"
  embedding: "text-embedding-3-small"
""",
        encoding="utf-8",
    )
    cfg = load_pipeline_config(config_file)
    assert isinstance(cfg, PipelineConfig)
    assert cfg.queries[0].query == "test query"
    assert cfg.models.chat == "gpt-4o-mini"
