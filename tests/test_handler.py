"""Integration tests for the proxy handler using pytest-aiohttp."""

import json
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from llm_proxy.config import Config, ModelConfig
from llm_proxy.proxy.handler import Handler

# Register dialects
import llm_proxy.translate.oaichat  # noqa: F401
import llm_proxy.translate.claude  # noqa: F401


async def _make_upstream(aiohttp_server, response_body, status=200):
    captured = {"model": "", "headers": {}, "body": b""}

    async def handle(request: web.Request):
        body = await request.read()
        captured["headers"] = dict(request.headers)
        captured["body"] = body
        try:
            payload = json.loads(body)
            captured["model"] = payload.get("model", "")
        except json.JSONDecodeError:
            pass
        return web.Response(
            body=json.dumps(response_body).encode(),
            content_type="application/json",
            status=status,
        )

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    server = await aiohttp_server(app)
    return server, captured


async def _make_proxy_client(aiohttp_client, cfg):
    handler = Handler(cfg)
    app = web.Application()
    for bu in cfg.unique_frontend_base_urls():
        app.router.add_routes(handler.routes(bu))

    async def cleanup(app):
        await handler.close()
    app.on_cleanup.append(cleanup)
    return await aiohttp_client(app)


async def test_config_token_replaces_client(aiohttp_server, aiohttp_client):
    server, captured = await _make_upstream(
        aiohttp_server,
        {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]},
    )
    cfg = Config(models=[ModelConfig(
        frontend_model_name="my-gpt4", backend_model_name="gpt-4",
        frontend_base_url="/openai", backend_base_url=f"http://localhost:{server.port}",
        backend_api_key="sk-config", backend_auth_header="Authorization",
        backend_auth_schema="Bearer",
    )])
    client = await _make_proxy_client(aiohttp_client, cfg)
    resp = await client.post(
        "/openai/v1/chat/completions",
        json={"model": "my-gpt4", "messages": [{"role": "user", "content": "hello"}]},
        headers={"Authorization": "Bearer sk-client"},
    )
    assert resp.status == 200
    assert captured["model"] == "gpt-4"
    assert captured["headers"].get("Authorization") == "Bearer sk-config"


async def test_model_not_found(aiohttp_server, aiohttp_client):
    server, _ = await _make_upstream(aiohttp_server, {})
    cfg = Config(models=[ModelConfig(
        frontend_model_name="other", backend_model_name="other",
        frontend_base_url="/openai", backend_base_url=f"http://localhost:{server.port}",
    )])
    client = await _make_proxy_client(aiohttp_client, cfg)
    resp = await client.post(
        "/openai/v1/chat/completions",
        json={"model": "nonexistent", "messages": []},
    )
    assert resp.status == 404


async def test_invalid_body(aiohttp_server, aiohttp_client):
    server, _ = await _make_upstream(aiohttp_server, {})
    cfg = Config(models=[ModelConfig(
        frontend_model_name="x", backend_model_name="x",
        frontend_base_url="/openai", backend_base_url=f"http://localhost:{server.port}",
    )])
    client = await _make_proxy_client(aiohttp_client, cfg)
    resp = await client.post("/openai/v1/chat/completions", data=b"not-json")
    assert resp.status == 400


async def test_translation_oaichat_to_claude(aiohttp_server, aiohttp_client):
    captured = {"body": b""}

    async def handle(request: web.Request):
        captured["body"] = await request.read()
        return web.Response(
            body=json.dumps({
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": "claude-3-5-sonnet-20241022",
                "content": [{"type": "text", "text": "Hello from Claude!"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }).encode(),
            content_type="application/json",
        )

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    server = await aiohttp_server(app)

    cfg = Config(models=[ModelConfig(
        frontend_model_name="my-claude", backend_model_name="claude-3-5-sonnet-20241022",
        frontend_base_url="/openai", backend_base_url=f"http://localhost:{server.port}",
        backend_api_key="sk-ant-test", backend_auth_header="x-api-key",
        frontend_dialect="openai-chat", backend_dialect="claude",
    )])
    client = await _make_proxy_client(aiohttp_client, cfg)
    resp = await client.post(
        "/openai/v1/chat/completions",
        json={"model": "my-claude", "messages": [{"role": "user", "content": "Say hello"}]},
        headers={"Authorization": "Bearer sk-client"},
    )
    assert resp.status == 200

    # Verify upstream received Claude format
    claude_req = json.loads(captured["body"])
    assert "max_tokens" in claude_req
    assert len(claude_req["messages"]) == 1
    assert claude_req["messages"][0]["role"] == "user"

    # Verify response is OpenAI Chat format
    oai_resp = await resp.json()
    assert "choices" in oai_resp
    assert len(oai_resp["choices"]) == 1
    assert oai_resp["choices"][0]["message"]["content"] == "Hello from Claude!"
