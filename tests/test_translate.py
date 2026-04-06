"""Tests for dialect translation."""

import json
import pytest

from llm_proxy.translate import registry
from llm_proxy.translate.canonical import (
    Message, Request, Response, Role, StopReason, TextBlock, ThinkingConfig,
    TokenUsage, ToolUseBlock, ToolResultBlock,
)

# Import to trigger registration
import llm_proxy.translate.oaichat  # noqa: F401
import llm_proxy.translate.claude  # noqa: F401
import llm_proxy.translate.oairesponses  # noqa: F401
import llm_proxy.translate.bedrock  # noqa: F401


# ---- OpenAI Chat ----

def test_oaichat_decode_simple_text():
    d = registry.get("openai-chat")
    body = b'{"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}],"stream":false}'
    req = d.decode_request(body)
    assert req.model == "gpt-4o"
    assert len(req.messages) == 1
    assert req.messages[0].role == Role.USER
    assert isinstance(req.messages[0].blocks[0], TextBlock)
    assert req.messages[0].blocks[0].text == "Hello"


def test_oaichat_decode_system_message():
    d = registry.get("openai-chat")
    body = json.dumps({"model": "gpt-4", "messages": [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Hi"},
    ]}).encode()
    req = d.decode_request(body)
    assert req.system == "You are helpful"
    assert len(req.messages) == 1


def test_oaichat_decode_tool_call():
    d = registry.get("openai-chat")
    body = json.dumps({"model": "gpt-4o", "messages": [
        {"role": "user", "content": "Search for cats"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": '{"query":"cats"}'}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Found 42 cats"},
    ]}).encode()
    req = d.decode_request(body)
    assert len(req.messages) == 3
    tb = req.messages[1].blocks[0]
    assert isinstance(tb, ToolUseBlock)
    assert tb.id == "call_1" and tb.name == "search"
    tr = req.messages[2].blocks[0]
    assert isinstance(tr, ToolResultBlock)
    assert tr.tool_name == "search"


def test_oaichat_roundtrip():
    d = registry.get("openai-chat")
    original = b'{"model":"gpt-4o","messages":[{"role":"user","content":"Hello"}],"stream":false}'
    req = d.decode_request(original)
    body, _ = d.encode_request(req)
    req2 = d.decode_request(body)
    assert req2.model == req.model
    assert len(req2.messages) == len(req.messages)


# ---- Claude ----

def test_claude_decode_simple_text():
    d = registry.get("claude")
    body = json.dumps({
        "model": "claude-3-5-sonnet-20241022", "max_tokens": 1024,
        "system": "Be helpful",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
    }).encode()
    req = d.decode_request(body)
    assert req.system == "Be helpful"
    assert isinstance(req.messages[0].blocks[0], TextBlock)
    assert req.messages[0].blocks[0].text == "Hello"


def test_claude_encode_sets_anthropic_version():
    d = registry.get("claude")
    req = Request(model="claude-3-5-sonnet-20241022", max_tokens=512,
                  messages=[Message(role=Role.USER, blocks=[TextBlock(text="Hi")])])
    _, headers = d.encode_request(req)
    assert "anthropic-version" in headers


def test_claude_decode_response():
    d = registry.get("claude")
    body = json.dumps({
        "id": "msg_abc", "model": "claude-3-5-sonnet-20241022",
        "content": [{"type": "text", "text": "Hello there"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }).encode()
    resp = d.decode_response(body)
    assert resp.id == "msg_abc"
    assert resp.stop_reason == StopReason.END_TURN
    assert isinstance(resp.blocks[0], TextBlock)
    assert resp.blocks[0].text == "Hello there"
    assert resp.usage.input_tokens == 10


# ---- Cross-dialect: OAI Chat → Claude ----

def test_translate_oaichat_to_claude():
    in_d = registry.get("openai-chat")
    up_d = registry.get("claude")
    oai_body = json.dumps({
        "model": "my-claude",
        "messages": [
            {"role": "system", "content": "You are a pirate"},
            {"role": "user", "content": "Say hello"},
        ],
        "max_tokens": 100, "temperature": 0.5,
    }).encode()
    can_req = in_d.decode_request(oai_body)
    can_req.model = "claude-3-5-sonnet-20241022"
    claude_body, headers = up_d.encode_request(can_req)
    assert "anthropic-version" in headers
    claude_req = json.loads(claude_body)
    assert claude_req["system"] == "You are a pirate"
    assert len(claude_req["messages"]) == 1


def test_translate_claude_to_oaichat():
    in_d = registry.get("claude")
    up_d = registry.get("openai-chat")
    claude_body = json.dumps({
        "model": "my-gpt4", "max_tokens": 1024, "system": "You are helpful",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
    }).encode()
    can_req = in_d.decode_request(claude_body)
    can_req.model = "gpt-4o"
    oai_body, _ = up_d.encode_request(can_req)
    oai_req = json.loads(oai_body)
    msgs = oai_req["messages"]
    assert len(msgs) >= 2
    assert msgs[0]["role"] == "system"


# ---- OpenAI Responses ----

def test_oairesponses_decode_request():
    d = registry.get("openai-responses")
    body = json.dumps({
        "model": "gpt-4o",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Hello"}]}],
        "instructions": "Be helpful",
        "max_output_tokens": 500,
    }).encode()
    req = d.decode_request(body)
    assert req.system == "Be helpful"
    assert req.max_tokens == 500
    assert len(req.messages) == 1


def test_oairesponses_decode_reasoning():
    d = registry.get("openai-responses")
    body = json.dumps({
        "model": "gpt-4o", "input": [],
        "reasoning": {"effort": "high", "summary": "auto"},
    }).encode()
    req = d.decode_request(body)
    assert req.thinking is not None and req.thinking.enabled
    assert req.thinking.budget_tokens == 15000


def test_oairesponses_decode_response():
    d = registry.get("openai-responses")
    body = json.dumps({
        "id": "resp_abc", "model": "gpt-4o",
        "output": [{"type": "message", "role": "assistant",
                     "content": [{"type": "output_text", "text": "Hi!"}]}],
        "status": "completed",
        "usage": {"input_tokens": 5, "output_tokens": 3},
    }).encode()
    resp = d.decode_response(body)
    assert len(resp.blocks) == 1
    assert isinstance(resp.blocks[0], TextBlock)
    assert resp.blocks[0].text == "Hi!"


# ---- Bedrock ----

def test_bedrock_encode_request():
    d = registry.get("bedrock")
    req = Request(model="us.anthropic.claude-sonnet-4-6", max_tokens=512,
                  messages=[Message(role=Role.USER, blocks=[TextBlock(text="Hello")])])
    body, headers = d.encode_request(req)
    assert headers == {}
    out = json.loads(body)
    assert out["anthropic_version"] == "bedrock-2023-05-31"
    assert "model" not in out
    assert "stream" not in out


def test_bedrock_build_upstream_path():
    d = registry.get("bedrock")
    assert d.build_upstream_path("", "", "us.anthropic.claude-sonnet-4-6", False) == \
        "/model/us.anthropic.claude-sonnet-4-6/invoke"
    assert d.build_upstream_path("", "", "us.anthropic.claude-sonnet-4-6", True) == \
        "/model/us.anthropic.claude-sonnet-4-6/invoke-with-response-stream"


def test_bedrock_decode_response():
    d = registry.get("bedrock")
    body = json.dumps({
        "id": "msg_bdrk_abc", "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "Hello there"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 12, "output_tokens": 5},
    }).encode()
    resp = d.decode_response(body)
    assert resp.id == "msg_bdrk_abc"
    assert resp.stop_reason == StopReason.END_TURN
    assert isinstance(resp.blocks[0], TextBlock)
    assert resp.blocks[0].text == "Hello there"
    assert resp.usage.input_tokens == 12


def test_bedrock_decode_request_no_model():
    d = registry.get("bedrock")
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31", "max_tokens": 200,
        "system": "Be helpful",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    }).encode()
    req = d.decode_request(body)
    assert req.model == ""
    assert req.system == "Be helpful"
    assert req.max_tokens == 200
    assert len(req.messages) == 1
