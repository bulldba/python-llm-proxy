"""OpenAI Chat Completions API dialect."""

from __future__ import annotations

import json
import time
from typing import Any

from aiohttp import web

from . import registry
from .canonical import (
    Block, ImageBlock, Message, Request, Response, Role, StopReason,
    StreamEvent, StreamEventType, TextBlock, ThinkingBlock, TokenUsage,
    Tool, ToolChoice, ToolResultBlock, ToolUseBlock,
)
from .dialect import Dialect, StreamDecoder, StreamEncoder


class OAIChatDialect(Dialect):
    def name(self) -> str:
        return "openai-chat"

    # ---- DecodeRequest ----

    def decode_request(self, body: bytes) -> Request:
        raw = json.loads(body)
        req = Request(
            model=raw.get("model", ""),
            stream=raw.get("stream", False),
            max_tokens=raw.get("max_tokens"),
            temperature=raw.get("temperature"),
            top_p=raw.get("top_p"),
            tool_choice=_decode_tool_choice(raw.get("tool_choice")),
        )
        for t in raw.get("tools") or []:
            fn = t.get("function", {})
            req.tools.append(Tool(
                name=fn.get("name", ""),
                description=fn.get("description", ""),
                parameters=fn.get("parameters"),
            ))
        # Build tool_call_id -> name map
        tc_id_to_name: dict[str, str] = {}
        for msg in raw.get("messages", []):
            if msg.get("role") == "assistant":
                for tc in msg.get("tool_calls") or []:
                    if tc.get("id"):
                        tc_id_to_name[tc["id"]] = tc.get("function", {}).get("name", "")

        for msg in raw.get("messages", []):
            role = msg.get("role", "")
            if role == "system":
                text = _content_to_text(msg.get("content"))
                req.system = (req.system + "\n" + text).strip() if req.system else text
            elif role == "user":
                blocks = _decode_content_parts(msg.get("content"))
                req.messages.append(Message(role=Role.USER, blocks=blocks))
            elif role == "assistant":
                blocks: list[Block] = []
                if msg.get("content") is not None:
                    blocks.extend(_decode_content_parts(msg["content"]))
                for tc in msg.get("tool_calls") or []:
                    inp = None
                    try:
                        inp = json.loads(tc["function"]["arguments"])
                    except (json.JSONDecodeError, KeyError):
                        pass
                    blocks.append(ToolUseBlock(
                        id=tc.get("id", ""), name=tc["function"]["name"], input=inp,
                    ))
                req.messages.append(Message(role=Role.ASSISTANT, blocks=blocks))
            elif role == "tool":
                text = _content_to_text(msg.get("content"))
                tool_call_id = msg.get("tool_call_id", "")
                req.messages.append(Message(role=Role.USER, blocks=[
                    ToolResultBlock(
                        tool_use_id=tool_call_id,
                        tool_name=tc_id_to_name.get(tool_call_id, ""),
                        blocks=[TextBlock(text=text)],
                    ),
                ]))
        return req

    # ---- EncodeRequest ----

    def encode_request(self, req: Request) -> tuple[bytes, dict[str, str]]:
        messages: list[dict] = []
        if req.system:
            messages.append({"role": "system", "content": req.system})
        for msg in req.messages:
            messages.extend(_encode_message(msg))
        tools = None
        if req.tools:
            tools = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters,
            }} for t in req.tools]
        out: dict[str, Any] = {"model": req.model, "messages": messages}
        if req.max_tokens is not None:
            out["max_tokens"] = req.max_tokens
        if req.temperature is not None:
            out["temperature"] = req.temperature
        if req.top_p is not None:
            out["top_p"] = req.top_p
        if req.stream:
            out["stream"] = True
        if tools:
            out["tools"] = tools
        tc = _encode_tool_choice(req.tool_choice)
        if tc is not None:
            out["tool_choice"] = tc
        return json.dumps(out).encode(), {}

    # ---- BuildUpstreamPath ----

    def build_upstream_path(self, incoming_path: str, mapped_base_url: str,
                            model: str, stream: bool) -> str:
        return "/chat/completions"

    # ---- DecodeResponse ----

    def decode_response(self, body: bytes) -> Response:
        raw = json.loads(body)
        resp = Response(id=raw.get("id", ""), model=raw.get("model", ""))
        choices = raw.get("choices") or []
        if choices:
            ch = choices[0]
            msg = ch.get("message", {})
            content = msg.get("content")
            if content:
                text = _content_to_text(content)
                if text:
                    resp.blocks.append(TextBlock(text=text))
            for tc in msg.get("tool_calls") or []:
                inp = None
                try:
                    inp = json.loads(tc["function"]["arguments"])
                except (json.JSONDecodeError, KeyError):
                    pass
                resp.blocks.append(ToolUseBlock(
                    id=tc.get("id", ""), name=tc["function"]["name"], input=inp,
                ))
            resp.stop_reason = _map_oai_stop(ch.get("finish_reason", ""))
        usage = raw.get("usage")
        if usage:
            resp.usage = TokenUsage(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
            )
        return resp

    # ---- EncodeResponse ----

    def encode_response(self, resp: Response, client_model: str) -> bytes:
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        for blk in resp.blocks:
            if isinstance(blk, TextBlock):
                text_parts.append(blk.text)
            elif isinstance(blk, ToolUseBlock):
                tool_calls.append({
                    "id": blk.id, "type": "function",
                    "function": {"name": blk.name, "arguments": json.dumps(blk.input)},
                })
        msg: dict[str, Any] = {"role": "assistant"}
        text = "".join(text_parts)
        if text:
            msg["content"] = text
        if tool_calls:
            msg["tool_calls"] = tool_calls
        usage = None
        if resp.usage:
            usage = {"prompt_tokens": resp.usage.input_tokens,
                     "completion_tokens": resp.usage.output_tokens}
        out = {
            "id": resp.id, "model": client_model,
            "choices": [{"message": msg, "finish_reason": _map_canonical_stop(resp.stop_reason)}],
        }
        if usage:
            out["usage"] = usage
        return json.dumps(out).encode()

    # ---- StreamDecoder ----

    def stream_decoder(self, reader: Any) -> StreamDecoder:
        return OAIChatStreamDecoder(reader)

    # ---- StreamEncoder ----

    def stream_encoder(self, response: web.StreamResponse,
                       client_model: str) -> StreamEncoder:
        return OAIChatStreamEncoder(response, client_model)


# ---- Stream implementations ----

class OAIChatStreamDecoder(StreamDecoder):
    def __init__(self, reader: Any):
        self._reader = reader
        self._stop_reason = StopReason.STOP
        self._usage: TokenUsage | None = None
        self._buffer = ""

    async def next(self) -> StreamEvent | None:
        async for line_bytes in self._reader:
            line = line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                return StreamEvent(type=StreamEventType.DONE,
                                   stop_reason=self._stop_reason, usage=self._usage)
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            usage = chunk.get("usage")
            if usage:
                self._usage = TokenUsage(
                    input_tokens=int(usage.get("prompt_tokens", 0)),
                    output_tokens=int(usage.get("completion_tokens", 0)),
                )
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            fr = ch.get("finish_reason")
            if fr:
                self._stop_reason = _map_oai_stop(fr)
            delta = ch.get("delta", {})
            content = delta.get("content")
            if content:
                return StreamEvent(type=StreamEventType.TEXT_DELTA, text_delta=content)
            reasoning = delta.get("reasoning_content")
            if reasoning:
                return StreamEvent(type=StreamEventType.THINKING_DELTA, thinking_delta=reasoning)
            tcs = delta.get("tool_calls") or []
            if tcs:
                tc = tcs[0]
                if tc.get("id"):
                    return StreamEvent(type=StreamEventType.TOOL_USE_START,
                                       tool_use_id=tc["id"],
                                       tool_name=tc.get("function", {}).get("name", ""))
                args = tc.get("function", {}).get("arguments", "")
                if args:
                    return StreamEvent(type=StreamEventType.TOOL_ARGS_DELTA, tool_args_delta=args)
        return None


class OAIChatStreamEncoder(StreamEncoder):
    def __init__(self, response: web.StreamResponse, client_model: str):
        self._resp = response
        self._model = client_model
        self._id = f"chatcmpl-{time.time_ns()}"
        self._created = int(time.time())
        self._tool_index = -1

    async def write(self, event: StreamEvent) -> None:
        if event.type == StreamEventType.TEXT_DELTA:
            await self._write_chunk({"delta": {"content": event.text_delta}, "finish_reason": None})
        elif event.type == StreamEventType.THINKING_DELTA:
            await self._write_chunk({"delta": {"reasoning_content": event.thinking_delta}, "finish_reason": None})
        elif event.type == StreamEventType.TOOL_USE_START:
            self._tool_index += 1
            await self._write_chunk({"delta": {"tool_calls": [{
                "index": self._tool_index, "id": event.tool_use_id, "type": "function",
                "function": {"name": event.tool_name, "arguments": ""},
            }]}, "finish_reason": None})
        elif event.type == StreamEventType.TOOL_ARGS_DELTA:
            await self._write_chunk({"delta": {"tool_calls": [{
                "index": self._tool_index,
                "function": {"arguments": event.tool_args_delta},
            }]}, "finish_reason": None})
        elif event.type == StreamEventType.DONE:
            fr = _map_canonical_stop(event.stop_reason)
            await self._write_chunk({"delta": {}, "finish_reason": fr})
            await self._resp.write(b"data: [DONE]\n\n")

    async def flush(self) -> None:
        pass

    async def _write_chunk(self, choice_fields: dict) -> None:
        choice_fields["index"] = 0
        chunk = {
            "id": self._id, "object": "chat.completion.chunk",
            "created": self._created, "model": self._model,
            "choices": [choice_fields],
        }
        data = json.dumps(chunk)
        await self._resp.write(f"data: {data}\n\n".encode())


# ---- Helpers ----

def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return ""


def _decode_content_parts(content: Any) -> list[Block]:
    if content is None:
        return []
    if isinstance(content, str):
        return [TextBlock(text=content)] if content else []
    if isinstance(content, list):
        blocks: list[Block] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            typ = item.get("type", "")
            if typ == "text":
                blocks.append(TextBlock(text=item.get("text", "")))
            elif typ == "image_url":
                img = item.get("image_url", {})
                url = img.get("url", "") if isinstance(img, dict) else ""
                if url.startswith("data:"):
                    mime, data = _parse_data_url(url)
                    blocks.append(ImageBlock(mime_type=mime, data=data))
                else:
                    blocks.append(ImageBlock(url=url))
        return blocks
    return []


def _parse_data_url(url: str) -> tuple[str, str]:
    url = url.removeprefix("data:")
    parts = url.split(",", 1)
    if len(parts) != 2:
        return "", url
    meta = parts[0].removesuffix(";base64")
    return meta, parts[1]


def _encode_message(msg: Message) -> list[dict]:
    if msg.role == Role.USER:
        tool_msgs: list[dict] = []
        content_parts: list[dict] = []
        for blk in msg.blocks:
            if isinstance(blk, ToolResultBlock):
                tool_msgs.append({
                    "role": "tool", "content": _extract_text(blk.blocks),
                    "tool_call_id": blk.tool_use_id,
                })
            elif isinstance(blk, TextBlock):
                content_parts.append({"type": "text", "text": blk.text})
            elif isinstance(blk, ImageBlock):
                url = blk.url or (f"data:{blk.mime_type};base64,{blk.data}" if blk.data else "")
                content_parts.append({"type": "image_url", "image_url": {"url": url}})
        if tool_msgs:
            return tool_msgs
        if len(content_parts) == 1 and content_parts[0]["type"] == "text":
            return [{"role": "user", "content": content_parts[0]["text"]}]
        return [{"role": "user", "content": content_parts}] if content_parts else [{"role": "user", "content": None}]
    elif msg.role == Role.ASSISTANT:
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        for blk in msg.blocks:
            if isinstance(blk, TextBlock):
                text_parts.append(blk.text)
            elif isinstance(blk, ToolUseBlock):
                tool_calls.append({
                    "id": blk.id, "type": "function",
                    "function": {"name": blk.name, "arguments": json.dumps(blk.input)},
                })
        m: dict[str, Any] = {"role": "assistant"}
        text = "".join(text_parts)
        if text:
            m["content"] = text
        if tool_calls:
            m["tool_calls"] = tool_calls
        return [m]
    elif msg.role == Role.SYSTEM:
        return [{"role": "system", "content": _extract_text(msg.blocks)}]
    return []


def _extract_text(blocks: list[Block]) -> str:
    return "".join(b.text for b in blocks if isinstance(b, TextBlock))


def _decode_tool_choice(v: Any) -> ToolChoice | None:
    if v is None:
        return None
    if isinstance(v, str):
        if v == "required":
            return ToolChoice(type="any")
        return ToolChoice(type=v)
    if isinstance(v, dict):
        name = ""
        fn = v.get("function")
        if isinstance(fn, dict):
            name = fn.get("name", "")
        return ToolChoice(type="tool", name=name)
    return None


def _encode_tool_choice(tc: ToolChoice | None) -> Any:
    if tc is None:
        return None
    if tc.type == "auto":
        return "auto"
    if tc.type == "none":
        return "none"
    if tc.type == "any":
        return "required"
    if tc.type == "tool":
        return {"type": "function", "function": {"name": tc.name}}
    return None


def _map_oai_stop(reason: str) -> StopReason:
    if reason == "tool_calls":
        return StopReason.TOOL_USE
    if reason == "length":
        return StopReason.MAX_TOKENS
    return StopReason.STOP


def _map_canonical_stop(reason: StopReason) -> str:
    if reason == StopReason.TOOL_USE:
        return "tool_calls"
    if reason == StopReason.MAX_TOKENS:
        return "length"
    return "stop"


# Register
registry.register(OAIChatDialect())
