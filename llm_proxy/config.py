"""Configuration loading and model lookup."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    frontend_model_name: str = ""
    frontend_base_url: str = ""
    frontend_dialect: str = ""
    backend_model_name: str = ""
    backend_base_url: str = ""
    backend_api_key: str = ""
    backend_auth_header: str = ""
    backend_auth_schema: str = ""
    backend_dialect: str = ""
    system_replacements: dict[str, str] = field(default_factory=dict)
    system_append: str = ""
    inject_progress: bool = False


@dataclass
class Config:
    port: int = 8080
    models: list[ModelConfig] = field(default_factory=list)

    def unique_frontend_base_urls(self) -> list[str]:
        seen: set[str] = set()
        urls: list[str] = []
        for m in self.models:
            if m.frontend_base_url not in seen:
                seen.add(m.frontend_base_url)
                urls.append(m.frontend_base_url)
        return urls

    def find_model(self, frontend_base_url: str, model_name: str) -> ModelConfig | None:
        for m in self.models:
            if m.frontend_base_url == frontend_base_url and m.frontend_model_name == model_name:
                return m
        return None


def load(path: str) -> Config:
    data = yaml.safe_load(Path(path).read_text())
    cfg = Config()
    server = data.get("server") or {}
    cfg.port = server.get("port", 8080) or 8080
    for m in data.get("models") or []:
        cfg.models.append(ModelConfig(
            frontend_model_name=m.get("frontend_model_name", ""),
            frontend_base_url=m.get("frontend_base_url", ""),
            frontend_dialect=m.get("frontend_dialect", ""),
            backend_model_name=m.get("backend_model_name", ""),
            backend_base_url=m.get("backend_base_url", ""),
            backend_api_key=m.get("backend_api_key", ""),
            backend_auth_header=m.get("backend_auth_header", ""),
            backend_auth_schema=m.get("backend_auth_schema", ""),
            backend_dialect=m.get("backend_dialect", ""),
            system_replacements=m.get("system_replacements") or {},
            system_append=m.get("system_append", ""),
            inject_progress=m.get("inject_progress", False),
        ))
    return cfg
