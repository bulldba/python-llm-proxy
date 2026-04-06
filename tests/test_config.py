"""Tests for config loading and model lookup."""

import tempfile
import os
import pytest

from llm_proxy.config import Config, ModelConfig, load

TEST_YAML = """
server:
  port: 9090
models:
  - frontend_model_name: gpt-4-proxy
    backend_model_name: gpt-4
    frontend_base_url: /openai
    backend_base_url: https://api.openai.com
    backend_api_key: sk-test
    backend_auth_header: Authorization
    backend_auth_schema: Bearer
  - frontend_model_name: claude-proxy
    backend_model_name: claude-3-5-sonnet-20241022
    frontend_base_url: /claude
    backend_base_url: https://api.anthropic.com
    backend_auth_header: x-api-key
"""


def _write_temp(content: str) -> str:
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(content)
    return path


def test_load():
    path = _write_temp(TEST_YAML)
    try:
        cfg = load(path)
        assert cfg.port == 9090
        assert len(cfg.models) == 2
        m0 = cfg.models[0]
        assert m0.frontend_model_name == "gpt-4-proxy"
        assert m0.backend_model_name == "gpt-4"
        assert m0.frontend_base_url == "/openai"
        assert m0.backend_base_url == "https://api.openai.com"
        assert m0.backend_api_key == "sk-test"
        assert m0.backend_auth_header == "Authorization"
        assert m0.backend_auth_schema == "Bearer"
        assert cfg.models[1].backend_auth_header == "x-api-key"
    finally:
        os.unlink(path)


def test_load_default_port():
    path = _write_temp("models: []\n")
    try:
        cfg = load(path)
        assert cfg.port == 8080
    finally:
        os.unlink(path)


def test_load_missing_file():
    with pytest.raises(Exception):
        load("/nonexistent/path.yaml")


def test_find_model():
    cfg = Config(models=[
        ModelConfig(frontend_model_name="gpt-4-proxy", backend_model_name="gpt-4", frontend_base_url="/openai"),
        ModelConfig(frontend_model_name="claude-proxy", backend_model_name="claude-3-5-sonnet-20241022", frontend_base_url="/claude"),
    ])
    m = cfg.find_model("/openai", "gpt-4-proxy")
    assert m is not None and m.backend_model_name == "gpt-4"
    m = cfg.find_model("/claude", "claude-proxy")
    assert m is not None and m.backend_model_name == "claude-3-5-sonnet-20241022"
    assert cfg.find_model("/openai", "nonexistent") is None
    assert cfg.find_model("/claude", "gpt-4-proxy") is None


def test_unique_frontend_base_urls():
    cfg = Config(models=[
        ModelConfig(frontend_base_url="/openai"),
        ModelConfig(frontend_base_url="/claude"),
        ModelConfig(frontend_base_url="/openai"),
        ModelConfig(frontend_base_url="/gemini"),
    ])
    urls = cfg.unique_frontend_base_urls()
    assert set(urls) == {"/openai", "/claude", "/gemini"}
    assert len(urls) == 3
