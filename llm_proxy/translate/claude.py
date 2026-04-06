"""Anthropic Claude Messages API dialect."""

from __future__ import annotations

import json
import time
from typing import Any

from aiohttp import web

from . import registry
from .canonical import (
    Block, ImageBlock, Message, Request, Response, Role, StopReason,
    StreamEvent, StreamEventType, TextBlock, ThinkingBlock, ThinkingConfig,
    TokenUsage, Tool, ToolChoice, ToolResultBlock, ToolUseBlock,
)
from .dialect import Dialect, StreamDecoder, StreamEncoder


class ClaudeDialect(Dialect):
    def name(self) -> str:
        return "claude"

    # ---- DecodeRequest ----

    def decode_request(self, body: bytes) -> Request:
        raw = json.loads(body)
        req = Request(
            model=raw.get("model", ""),
            system=_parse_system_field(raw.get("system")),
            stream=raw.get("stream", False),
            temperature=raw.get("temperature"),
            top_p=raw.get("top_p"),
        )
        max_tokens = raw.get("max_tokens")
        if max_tokens and max_tokens > 0:
            req.max_tokens = max_tokens
        thinking = raw.get("thinking")
        if thinking and thinking.get("type") == "enabled":
            req.thinking = ThinkingConfig(
                enabled=True, budget_tokens=thinking.get("budget_tokens", 0),
            )
        tc = raw.get("tool_choice")
        if tc:
            req.tool_choice = ToolChoice(type=tc.get("type", ""), name=tc.get("name", ""))
        for t in raw.get("tools") or []:
            req.tools.append(Tool(
                name=t.get("name", ""), description=t.get("description", ""),
                parameters=t.get("input_schema"),
            ))
        # Build tool_use_id -> name map
        tool_id_to_name: dict[str, str] = {}
        for msg in raw.get("messages", []):
            for cb in _parse_content_field(msg.get("content")):
                if cb.get("type") == "tool_use":
                    tool_id_to_name[cb.get("id", "")] = cb.get("name", "")

        for msg in raw.get("messages", []):
            role = Role.USER if msg.get("role") != "assistant" else Role.ASSISTANT
            blocks = _decode_blocks(_parse_content_field(msg.get("content")), tool_id_to_name)
            req.messages.append(Message(role=role, blocks=blocks))
        return req

    # ---- EncodeRequest ----

    def encode_request(self, req: Request) -> tuple[bytes, dict[str, str]]:
        max_tokens = req.max_tokens if req.max_tokens is not None else 1024
        out: dict[str, Any] = {
            "model": req.model,
            "max_tokens": max_tokens,
        }
        if req.system:
            out["system"] = req.system
        if req.temperature is not None:
            out["temperature"] = req.temperature
        if req.top_p is not None:
            out["top_p"] = req.top_p
        if req.stream:
            out["stream"] = True
        if req.thinking and req.thinking.enabled:
            out["thinking"] = {"type": "enabled", "budget_tokens": req.thinking.budget_tokens}
        if req.tool_choice:
            tc = _encode_tool_choice(req.tool_choice)
            if tc:
                out["tool_choice"] = tc
        if req.tools:
            out["tools"] = [{"name": t.name, "description": t.description,
                             "input_schema": t.parameters} for t in req.tools]
        messages = []
        for msg in req.messages:
            m = _encode_message(msg)
            if m:
                messages.append(m)
        out["messages"] = messages
        headers = {"anthropic-version": "2023-06-01"}
        return json.dumps(out).encode(), headers

    # ---- BuildUpstreamPath ----

    def build_upstream_path(self, incoming_path: str, mapped_base_url: str,
                            model: str, stream: bool) -> str:
        return "/messages"

    # ---- DecodeResponse ----

    def decode_response(self, body: bytes) -> Response:
        raw = json.loads(body)
        resp = Response(
            id=raw.get("id", ""),
            model=raw.get("model", ""),
            stop_reason=_map_stop(raw.get("stop_reason", "")),
            blocks=_decode_blocks(raw.get("content") or [], None),
        )
        usage = raw.get("usage")
        if usage:
            resp.usage = TokenUsage(
                input_tokens=usage.get("input_tokens", 0),
                output_tokens=usage.get("output_tokens", 0),
            )
        return resp

    # ---- EncodeResponse ----

    def encode_response(self, resp: Response, client_model: str) -> bytes:
        content = [b for blk in resp.blocks if (b := _encode_block(blk)) is not None]
        out: dict[str, Any] = {
            "id": resp.id, "model": client_model,
            "content": content,
            "stop_reason": _map_canonical_stop(resp.stop_reason),
        }
        if resp.usage:
            out["usage"] = {"input_tokens": resp.usage.input_tokens,
                            "output_tokens": resp.usage.output_tokens}
        return json.dumps(out).encode()

    # ---- StreamDecoder ----

    def stream_decoder(self, reader: Any) -> StreamDecoder:
        return ClaudeStreamDecoder(reader)

    # ---- StreamEncoder ----

    def stream_encoder(self, response: web.StreamResponse,
                       client_model: str) -> StreamEncoder:
        return ClaudeStreamEncoder(response, client_model)


# ---- Stream implementations ----

class ClaudeStreamDecoder(StreamDecoder):
    def __init__(self, reader: Any):
        self._reader = reader
        self._pending_event = ""
        self._current_block = ""
        self._current_tool_id = ""
        self._current_tool_name = ""
        self._stop_reason = StopReason.END_TURN
        self._input_tokens = 0
        self._output_tokens = 0

    async def next(self) -> StreamEvent | None:
        async for line_bytes in self._reader:
            line = line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event: "):
                self._pending_event = line[7:]
                continue
            if not line.startswith("data: "):
                continue
            data = line[6:]
            evt = self._pending_event
            if evt == "message_start":
                try:
                    parsed = json.loads(data)
                    self._input_tokens = parsed.get("message", {}).get("usage", {}).get("input_tokens", 0)
                except json.JSONDecodeError:
                    pass
            elif evt == "content_block_start":
                try:
                    parsed = json.loads(data)
                    cb = parsed.get("content_block", {})
                    self._current_block = cb.get("type", "")
                    if self._current_block == "tool_use":
                        self._current_tool_id = cb.get("id", "")
                        self._current_tool_name = cb.get("name", "")
                        return StreamEvent(type=StreamEventType.TOOL_USE_START,
                                           tool_use_id=self._current_tool_id,
                                           tool_name=self._current_tool_name)
                except json.JSONDecodeError:
                    pass
            elif evt == "content_block_delta":
                try:
                    parsed = json.loads(data)
                    delta = parsed.get("delta", {})
                    dt = delta.get("type", "")
                    if dt == "text_delta" and delta.get("text"):
                        return StreamEvent(type=StreamEventType.TEXT_DELTA, text_delta=delta["text"])
                    if dt == "thinking_delta" and delta.get("thinking"):
                        return StreamEvent(type=StreamEventType.THINKING_DELTA, thinking_delta=delta["thinking"])
                    if dt == "input_json_delta" and delta.get("partial_json"):
                        return StreamEvent(type=StreamEventType.TOOL_ARGS_DELTA, tool_args_delta=delta["partial_json"])
                except json.JSONDecodeError:
                    pass
            elif evt == "message_delta":
                try:
                    parsed = json.loads(data)
                    self._stop_reason = _map_stop(parsed.get("delta", {}).get("stop_reason", ""))
                    self._output_tokens = parsed.get("usage", {}).get("output_tokens", 0)
                except json.JSONDecodeError:
                    pass
            elif evt == "message_stop":
                return StreamEvent(
                    type=StreamEventType.DONE, stop_reason=self._stop_reason,
                    usage=TokenUsage(input_tokens=self._input_tokens, output_tokens=self._output_tokens),
                )
        return None


class ClaudeStreamEncoder(StreamEncoder):
    def __init__(self, response: web.StreamResponse, client_model: str):
        self._resp = response
        self._model = client_model
        self._id = f"msg_{time.time_ns()}"
        self._block_index = 0
        self._current_block_type = ""
        self._sent_start = False

    async def write(self, event: StreamEvent) -> None:
        if not self._sent_start:
            self._sent_start = True
            await self._write_sse("message_start", {
                "type": "message_start",
                "message": {
                    "id": self._id, "type": "message", "role": "assistant",
                    "model": self._model, "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 1},
                },
            })
        if event.type == StreamEventType.TEXT_DELTA:
            await self._ensure_block("text", {"type": "text", "text": ""})
            await self._write_sse("content_block_delta", {
                "type": "content_block_delta", "index": self._block_index - 1,
                "delta": {"type": "text_delta", "text": event.text_delta},
            })
        elif event.type == StreamEventType.THINKING_DELTA:
            await self._ensure_block("thinking", {"type": "thinking", "thinking": ""})
            await self._write_sse("content_block_delta", {
                "type": "content_block_delta", "index": self._block_index - 1,
                "delta": {"type": "thinking_delta", "thinking": event.thinking_delta},
            })
        elif event.type == StreamEventType.TOOL_USE_START:
            await self._close_block()
            if event.thought_signature:
                await self._write_sse("content_block_start", {
                    "type": "content_block_start", "index": self._block_index,
                    "content_block": {"type": "redacted_thinking", "data": event.thought_signature},
                })
                await self._write_sse("content_block_stop", {
                    "type": "content_block_stop", "index": self._block_index,
                })
                self._block_index += 1
            await self._write_sse("content_block_start", {
                "type": "content_block_start", "index": self._block_index,
                "content_block": {"type": "tool_use", "id": event.tool_use_id,
                                  "name": event.tool_name, "input": {}},
            })
            self._current_block_type = "tool_use"
            self._block_index += 1
        elif event.type == StreamEventType.TOOL_ARGS_DELTA:
            await self._write_sse("content_block_delta", {
                "type": "content_block_delta", "index": self._block_index - 1,
                "delta": {"type": "input_json_delta", "partial_json": event.tool_args_delta},
            })
        elif event.type == StreamEventType.DONE:
            await self._close_block()
            usage = None
            if event.usage:
                usage = {"output_tokens": event.usage.output_tokens}
            await self._write_sse("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": _map_canonical_stop(event.stop_reason), "stop_sequence": None},
                "usage": usage,
            })
            await self._write_sse("message_stop", {"type": "message_stop"})

    async def flush(self) -> None:
        pass

    async def _ensure_block(self, block_type: str, block_data: dict) -> None:
        if self._current_block_type == block_type:
            return
        await self._close_block()
        await self._write_sse("content_block_start", {
            "type": "content_block_start", "index": self._block_index,
            "content_block": block_data,
        })
        self._current_block_type = block_type
        self._block_index += 1

    async def _close_block(self) -> None:
        if not self._current_block_type:
            return
        await self._write_sse("content_block_stop", {
            "type": "content_block_stop", "index": self._block_index - 1,
        })
        self._current_block_type = ""

    async def _write_sse(self, event_name: str, data: Any) -> None:
        payload = json.dumps(data)
        await self._resp.write(f"event: {event_name}\ndata: {payload}\n\n".encode())


# ---- Helpers ----

def _parse_system_field(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = [b.get("text", "") for b in raw if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
        return "\n".join(parts)
    return ""


def _parse_content_field(raw: Any) -> list[dict]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [{"type": "text", "text": raw}]
    if isinstance(raw, list):
        return raw
    return []


def _decode_blocks(cbs: list[dict], tool_id_to_name: dict[str, str] | None) -> list[Block]:
    blocks: list[Block] = []
    for cb in cbs:
        if not isinstance(cb, dict):
            continue
        typ = cb.get("type", "")
        if typ == "text":
            blocks.append(TextBlock(text=cb.get("text", "")))
        elif typ == "thinking":
            blocks.append(ThinkingBlock(content=cb.get("thinking", ""), signature=cb.get("signature", "")))
        elif typ == "redacted_thinking":
            blocks.append(ThinkingBlock(signature=cb.get("data", "")))
        elif typ == "image":
            src = cb.get("source") or {}
            if src.get("type") == "base64":
                blocks.append(ImageBlock(mime_type=src.get("media_type", ""), data=src.get("data", "")))
            else:
                blocks.append(ImageBlock(url=src.get("url", "")))
        elif typ == "tool_use":
            blocks.append(ToolUseBlock(id=cb.get("id", ""), name=cb.get("name", ""), input=cb.get("input")))
        elif typ == "tool_result":
            name = ""
            if tool_id_to_name:
                name = tool_id_to_name.get(cb.get("tool_use_id", ""), "")
            inner = _parse_content_field(cb.get("content"))
            blocks.append(ToolResultBlock(
                tool_use_id=cb.get("tool_use_id", ""), tool_name=name,
                blocks=_decode_blocks(inner, tool_id_to_name), is_error=cb.get("is_error", False),
            ))
    return blocks


def _encode_message(msg: Message) -> dict | None:
    if msg.role == Role.USER:
        role = "user"
    elif msg.role == Role.ASSISTANT:
        role = "assistant"
    else:
        return None
    blocks = [b for blk in msg.blocks if (b := _encode_block(blk)) is not None]
    return {"role": role, "content": blocks}


def _encode_block(blk: Block) -> dict | None:
    if isinstance(blk, TextBlock):
        return {"type": "text", "text": blk.text}
    if isinstance(blk, ThinkingBlock):
        if not blk.content and blk.signature:
            return {"type": "redacted_thinking", "data": blk.signature}
        return {"type": "thinking", "thinking": blk.content, "signature": blk.signature}
    if isinstance(blk, ImageBlock):
        if blk.data:
            return {"type": "image", "source": {"type": "base64", "media_type": blk.mime_type, "data": blk.data}}
        return {"type": "image", "source": {"type": "url", "url": blk.url}}
    if isinstance(blk, ToolUseBlock):
        return {"type": "tool_use", "id": blk.id, "name": blk.name, "input": blk.input}
    if isinstance(blk, ToolResultBlock):
        inner = [b for inner_blk in blk.blocks if (b := _encode_block(inner_blk)) is not None]
        return {"type": "tool_result", "tool_use_id": blk.tool_use_id, "content": inner, "is_error": blk.is_error}
    return None


def _encode_tool_choice(tc: ToolChoice) -> dict | None:
    if tc.type == "auto":
        return {"type": "auto"}
    if tc.type == "any":
        return {"type": "any"}
    if tc.type == "tool":
        return {"type": "tool", "name": tc.name}
    return None


def _map_stop(reason: str) -> StopReason:
    return {"end_turn": StopReason.END_TURN, "max_tokens": StopReason.MAX_TOKENS,
            "tool_use": StopReason.TOOL_USE}.get(reason, StopReason.END_TURN)


def _map_canonical_stop(r: StopReason) -> str:
    return {StopReason.MAX_TOKENS: "max_tokens", StopReason.TOOL_USE: "tool_use"}.get(r, "end_turn")


# Register
registry.register(ClaudeDialect())
