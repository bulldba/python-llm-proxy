"""OpenAI Responses API dialect (used by Codex CLI 2025)."""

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


class OAIResponsesDialect(Dialect):
    def name(self) -> str:
        return "openai-responses"

    # ---- DecodeRequest ----

    def decode_request(self, body: bytes) -> Request:
        raw = json.loads(body)
        req = Request(
            model=raw.get("model", ""),
            system=raw.get("instructions", ""),
            stream=raw.get("stream", False),
            max_tokens=raw.get("max_output_tokens"),
            temperature=raw.get("temperature"),
            top_p=raw.get("top_p"),
        )
        reasoning = raw.get("reasoning")
        if reasoning:
            req.thinking = ThinkingConfig(
                enabled=True, budget_tokens=_effort_to_budget(reasoning.get("effort", "medium")),
            )
        for t in raw.get("tools") or []:
            req.tools.append(Tool(name=t.get("name", ""), description=t.get("description", ""),
                                  parameters=t.get("parameters")))
        input_items = raw.get("input") or []
        # Build call_id -> name map
        call_id_to_name: dict[str, str] = {}
        for item in input_items:
            if isinstance(item, dict) and item.get("type") == "function_call":
                cid = item.get("call_id", "")
                if cid:
                    call_id_to_name[cid] = item.get("name", "")

        # Extract system messages from input
        system_parts: list[str] = []
        if req.system:
            system_parts.append(req.system)
        for item in input_items:
            if isinstance(item, dict) and item.get("role") == "system":
                s = item.get("content", "")
                if isinstance(s, str) and s:
                    system_parts.append(s)
        if system_parts:
            req.system = "\n".join(system_parts)
        req.messages = _decode_input_items(input_items, call_id_to_name)
        return req

    # ---- EncodeRequest ----

    def encode_request(self, req: Request) -> tuple[bytes, dict[str, str]]:
        input_items: list[Any] = []
        for msg in req.messages:
            input_items.extend(_encode_message_to_input(msg))
        tools = None
        if req.tools:
            tools = [{"type": "function", "name": t.name, "description": t.description,
                      "parameters": t.parameters} for t in req.tools]
        out: dict[str, Any] = {"model": req.model, "input": input_items}
        if req.system:
            out["instructions"] = req.system
        if req.max_tokens is not None:
            out["max_output_tokens"] = req.max_tokens
        if req.temperature is not None:
            out["temperature"] = req.temperature
        if req.top_p is not None:
            out["top_p"] = req.top_p
        if req.stream:
            out["stream"] = True
        if tools:
            out["tools"] = tools
        if req.thinking and req.thinking.enabled:
            out["reasoning"] = {"effort": _budget_to_effort(req.thinking.budget_tokens), "summary": "auto"}
        return json.dumps(out).encode(), {}

    # ---- BuildUpstreamPath ----

    def build_upstream_path(self, incoming_path: str, mapped_base_url: str,
                            model: str, stream: bool) -> str:
        return "/responses"

    # ---- DecodeResponse ----

    def decode_response(self, body: bytes) -> Response:
        raw = json.loads(body)
        resp = Response(id=raw.get("id", ""), model=raw.get("model", ""))
        for item in raw.get("output") or []:
            typ = item.get("type", "")
            if typ == "reasoning":
                parts = []
                for s in item.get("summary") or []:
                    parts.append(s.get("text", ""))
                text = "".join(parts)
                if text:
                    resp.blocks.append(ThinkingBlock(content=text, is_summary=True))
            elif typ == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text" and part.get("text"):
                        resp.blocks.append(TextBlock(text=part["text"]))
            elif typ == "function_call":
                inp = None
                try:
                    inp = json.loads(item.get("arguments", ""))
                except json.JSONDecodeError:
                    pass
                resp.blocks.append(ToolUseBlock(id=item.get("call_id", ""), name=item.get("name", ""), input=inp))
        has_tool = any(isinstance(b, ToolUseBlock) for b in resp.blocks)
        resp.stop_reason = StopReason.TOOL_USE if has_tool else StopReason.END_TURN
        usage = raw.get("usage")
        if usage:
            resp.usage = TokenUsage(input_tokens=usage.get("input_tokens", 0),
                                    output_tokens=usage.get("output_tokens", 0))
        return resp

    # ---- EncodeResponse ----

    def encode_response(self, resp: Response, client_model: str) -> bytes:
        output: list[dict] = []
        for blk in resp.blocks:
            if isinstance(blk, ThinkingBlock):
                output.append({"type": "reasoning", "summary": [{"type": "summary_text", "text": blk.content}]})
            elif isinstance(blk, TextBlock):
                output.append({"type": "message", "role": "assistant",
                               "content": [{"type": "output_text", "text": blk.text}]})
            elif isinstance(blk, ToolUseBlock):
                output.append({"type": "function_call", "call_id": blk.id, "name": blk.name,
                               "arguments": json.dumps(blk.input)})
        out: dict[str, Any] = {"id": resp.id, "model": client_model, "output": output, "status": "completed"}
        if resp.usage:
            out["usage"] = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return json.dumps(out).encode()

    # ---- StreamDecoder ----

    def stream_decoder(self, reader: Any) -> StreamDecoder:
        return OAIRespStreamDecoder(reader)

    # ---- StreamEncoder ----

    def stream_encoder(self, response: web.StreamResponse,
                       client_model: str) -> StreamEncoder:
        return OAIRespStreamEncoder(response, client_model)


# ---- Stream implementations ----

class OAIRespStreamDecoder(StreamDecoder):
    def __init__(self, reader: Any):
        self._reader = reader
        self._stop_reason = StopReason.END_TURN
        self._usage: TokenUsage | None = None
        self._current_func_call_id = ""
        self._received_args_delta = False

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
                evt = json.loads(data)
            except json.JSONDecodeError:
                continue
            evt_type = evt.get("type", "")
            if evt_type == "response.output_text.delta":
                delta = evt.get("delta", "")
                if delta:
                    return StreamEvent(type=StreamEventType.TEXT_DELTA, text_delta=delta)
            elif evt_type == "response.reasoning_summary_text.delta":
                delta = evt.get("delta", "")
                if delta:
                    return StreamEvent(type=StreamEventType.THINKING_DELTA, thinking_delta=delta)
            elif evt_type == "response.output_item.added":
                item = evt.get("item") or {}
                if item.get("type") == "function_call":
                    cid = item.get("call_id", "")
                    name = item.get("name", "")
                    self._current_func_call_id = cid
                    self._received_args_delta = False
                    if cid or name:
                        return StreamEvent(type=StreamEventType.TOOL_USE_START,
                                           tool_use_id=cid, tool_name=name)
            elif evt_type == "response.function_call.arguments.delta":
                delta = evt.get("delta", "")
                if delta:
                    self._received_args_delta = True
                    return StreamEvent(type=StreamEventType.TOOL_ARGS_DELTA, tool_args_delta=delta)
            elif evt_type == "response.function_call.arguments.done":
                args = evt.get("arguments", "")
                if args:
                    return StreamEvent(type=StreamEventType.TOOL_ARGS_DELTA, tool_args_delta=args)
            elif evt_type == "response.output_item.done":
                item = evt.get("item") or {}
                if item.get("type") == "function_call":
                    args = item.get("arguments", "")
                    if args and not self._received_args_delta:
                        return StreamEvent(type=StreamEventType.TOOL_ARGS_DELTA, tool_args_delta=args)
            elif evt_type == "response.completed":
                response = evt.get("response") or {}
                usage = response.get("usage") or {}
                if usage:
                    self._usage = TokenUsage(
                        input_tokens=int(usage.get("input_tokens", 0)),
                        output_tokens=int(usage.get("output_tokens", 0)),
                    )
                return StreamEvent(type=StreamEventType.DONE,
                                   stop_reason=self._stop_reason, usage=self._usage)
        return None


class OAIRespStreamEncoder(StreamEncoder):
    def __init__(self, response: web.StreamResponse, client_model: str):
        self._resp = response
        self._model = client_model
        now = time.time_ns()
        self._id = f"resp_{now}"
        self._msg_id = f"msg_{now}"
        self._rs_id = f"rs_{now}"
        self._fc_id = f"fc_{now}"
        self._out_index = 0
        self._sent_created = False
        self._sent_msg_start = False
        self._sent_text_start = False
        self._sent_think_start = False
        self._accumulated_text = ""

    async def write(self, event: StreamEvent) -> None:
        if event.type == StreamEventType.TEXT_DELTA:
            await self._ensure_text_start()
            self._accumulated_text += event.text_delta
            await self._write_sse("response.output_text.delta", {
                "type": "response.output_text.delta", "item_id": self._msg_id,
                "output_index": self._out_index, "content_index": 0, "delta": event.text_delta,
            })
        elif event.type == StreamEventType.THINKING_DELTA:
            await self._ensure_created()
            if not self._sent_think_start:
                self._sent_think_start = True
                await self._write_sse("response.output_item.added", {
                    "type": "response.output_item.added", "output_index": self._out_index,
                    "item": {"id": self._rs_id, "type": "reasoning", "status": "in_progress", "summary": []},
                })
                await self._write_sse("response.reasoning_summary_part.added", {
                    "type": "response.reasoning_summary_part.added", "item_id": self._rs_id,
                    "output_index": self._out_index, "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                })
            await self._write_sse("response.reasoning_summary_text.delta", {
                "type": "response.reasoning_summary_text.delta", "item_id": self._rs_id,
                "output_index": self._out_index, "summary_index": 0, "delta": event.thinking_delta,
            })
        elif event.type == StreamEventType.TOOL_USE_START:
            await self._ensure_created()
            if self._sent_text_start:
                await self._close_text_part()
            self._out_index += 1
            await self._write_sse("response.output_item.added", {
                "type": "response.output_item.added", "output_index": self._out_index,
                "item": {"type": "function_call", "id": self._fc_id, "call_id": event.tool_use_id,
                         "name": event.tool_name, "arguments": "", "status": "in_progress"},
            })
        elif event.type == StreamEventType.TOOL_ARGS_DELTA:
            await self._write_sse("response.function_call.arguments.delta", {
                "type": "response.function_call.arguments.delta", "item_id": self._fc_id,
                "output_index": self._out_index, "delta": event.tool_args_delta,
            })
        elif event.type == StreamEventType.DONE:
            if self._sent_text_start:
                await self._close_text_part()
            output_items: list[dict] = []
            if self._sent_msg_start:
                content_parts: list[dict] = []
                if self._sent_text_start or self._accumulated_text:
                    content_parts.append({"type": "output_text", "text": self._accumulated_text})
                output_items.append({"id": self._msg_id, "type": "message", "role": "assistant",
                                     "status": "completed", "content": content_parts})
            usage_map = None
            if event.usage:
                usage_map = {"input_tokens": event.usage.input_tokens,
                             "output_tokens": event.usage.output_tokens,
                             "total_tokens": event.usage.input_tokens + event.usage.output_tokens}
            await self._write_sse("response.completed", {
                "type": "response.completed",
                "response": {"id": self._id, "object": "response",
                             "created_at": int(time.time()), "model": self._model,
                             "status": "completed", "output": output_items, "usage": usage_map},
            })

    async def flush(self) -> None:
        pass

    async def _ensure_created(self) -> None:
        if self._sent_created:
            return
        self._sent_created = True
        now = int(time.time())
        base = {"id": self._id, "object": "response", "created_at": now,
                "model": self._model, "status": "in_progress", "output": []}
        await self._write_sse("response.created", {"type": "response.created", "response": base})
        await self._write_sse("response.in_progress", {"type": "response.in_progress", "response": base})

    async def _ensure_msg_start(self) -> None:
        await self._ensure_created()
        if self._sent_msg_start:
            return
        self._sent_msg_start = True
        await self._write_sse("response.output_item.added", {
            "type": "response.output_item.added", "output_index": self._out_index,
            "item": {"id": self._msg_id, "type": "message", "role": "assistant",
                     "status": "in_progress", "content": []},
        })

    async def _ensure_text_start(self) -> None:
        await self._ensure_msg_start()
        if self._sent_text_start:
            return
        self._sent_text_start = True
        await self._write_sse("response.content_part.added", {
            "type": "response.content_part.added", "item_id": self._msg_id,
            "output_index": self._out_index, "content_index": 0,
            "part": {"type": "output_text", "text": ""},
        })

    async def _close_text_part(self) -> None:
        await self._write_sse("response.output_text.done", {
            "type": "response.output_text.done", "item_id": self._msg_id,
            "output_index": self._out_index, "content_index": 0, "text": self._accumulated_text,
        })
        await self._write_sse("response.content_part.done", {
            "type": "response.content_part.done", "item_id": self._msg_id,
            "output_index": self._out_index, "content_index": 0,
            "part": {"type": "output_text", "text": self._accumulated_text},
        })
        await self._write_sse("response.output_item.done", {
            "type": "response.output_item.done", "output_index": self._out_index,
            "item": {"id": self._msg_id, "type": "message", "role": "assistant",
                     "status": "completed",
                     "content": [{"type": "output_text", "text": self._accumulated_text}]},
        })

    async def _write_sse(self, event_name: str, data: Any) -> None:
        payload = json.dumps(data)
        await self._resp.write(f"event: {event_name}\ndata: {payload}\n\n".encode())


# ---- Helpers ----

def _decode_input_items(items: list, call_id_to_name: dict[str, str]) -> list[Message]:
    messages: list[Message] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        typ = item.get("type", "")
        role = item.get("role", "")
        if role == "system":
            continue  # handled separately
        if role == "user" or (typ == "message" and role == "user"):
            blocks = _decode_input_content(item.get("content"))
            if blocks:
                messages.append(Message(role=Role.USER, blocks=blocks))
        elif typ == "message" and role == "assistant":
            blocks = _decode_output_content(item.get("content"))
            if blocks:
                messages.append(Message(role=Role.ASSISTANT, blocks=blocks))
        elif typ == "reasoning":
            text = _extract_summary_text(item.get("summary"))
            if text:
                messages.append(Message(role=Role.ASSISTANT,
                                        blocks=[ThinkingBlock(content=text, is_summary=True)]))
        elif typ == "function_call":
            cid = item.get("call_id", "")
            name = item.get("name", "")
            inp = None
            try:
                inp = json.loads(item.get("arguments", ""))
            except json.JSONDecodeError:
                pass
            messages.append(Message(role=Role.ASSISTANT,
                                    blocks=[ToolUseBlock(id=cid, name=name, input=inp)]))
        elif typ == "function_call_output":
            cid = item.get("call_id", "")
            output = item.get("output", "")
            messages.append(Message(role=Role.USER, blocks=[
                ToolResultBlock(tool_use_id=cid, tool_name=call_id_to_name.get(cid, ""),
                                blocks=[TextBlock(text=output)]),
            ]))
    return messages


def _decode_input_content(raw: Any) -> list[Block]:
    if isinstance(raw, str):
        return [TextBlock(text=raw)] if raw else []
    if not isinstance(raw, list):
        return []
    blocks: list[Block] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        typ = item.get("type", "")
        if typ == "input_text":
            blocks.append(TextBlock(text=item.get("text", "")))
        elif typ == "input_image":
            url = item.get("image_url", "")
            if isinstance(url, dict):
                url = url.get("url", "")
            if isinstance(url, str) and url.startswith("data:"):
                mime, data = _parse_data_url(url)
                blocks.append(ImageBlock(mime_type=mime, data=data))
            else:
                blocks.append(ImageBlock(url=url if isinstance(url, str) else ""))
    return blocks


def _decode_output_content(raw: Any) -> list[Block]:
    if not isinstance(raw, list):
        return []
    blocks: list[Block] = []
    for item in raw:
        if isinstance(item, dict) and item.get("type") == "output_text":
            blocks.append(TextBlock(text=item.get("text", "")))
    return blocks


def _extract_summary_text(raw: Any) -> str:
    if not isinstance(raw, list):
        return ""
    parts = []
    for item in raw:
        if isinstance(item, dict) and item.get("type") == "summary_text":
            parts.append(item.get("text", ""))
    return "".join(parts)


def _encode_message_to_input(msg: Message) -> list[Any]:
    items: list[Any] = []
    if msg.role == Role.USER:
        tool_outputs: list[dict] = []
        content_parts: list[dict] = []
        for blk in msg.blocks:
            if isinstance(blk, ToolResultBlock):
                tool_outputs.append({"type": "function_call_output", "call_id": blk.tool_use_id,
                                     "output": _extract_text(blk.blocks)})
            elif isinstance(blk, TextBlock):
                content_parts.append({"type": "input_text", "text": blk.text})
            elif isinstance(blk, ImageBlock):
                url = blk.url or (f"data:{blk.mime_type};base64,{blk.data}" if blk.data else "")
                content_parts.append({"type": "input_image", "image_url": url})
        items.extend(tool_outputs)
        if content_parts:
            items.append({"role": "user", "content": content_parts})
    elif msg.role == Role.ASSISTANT:
        text_parts: list[dict] = []
        for blk in msg.blocks:
            if isinstance(blk, ThinkingBlock):
                items.append({"type": "reasoning",
                              "summary": [{"type": "summary_text", "text": blk.content}]})
            elif isinstance(blk, TextBlock):
                text_parts.append({"type": "output_text", "text": blk.text})
            elif isinstance(blk, ToolUseBlock):
                items.append({"type": "function_call", "call_id": blk.id,
                              "name": blk.name, "arguments": json.dumps(blk.input)})
        if text_parts:
            items.append({"type": "message", "role": "assistant", "content": text_parts})
    return items


def _extract_text(blocks: list[Block]) -> str:
    return "".join(b.text for b in blocks if isinstance(b, TextBlock))


def _parse_data_url(url: str) -> tuple[str, str]:
    url = url.removeprefix("data:")
    parts = url.split(",", 1)
    if len(parts) != 2:
        return "", url
    meta = parts[0].removesuffix(";base64")
    return meta, parts[1]


def _effort_to_budget(effort: str) -> int:
    return {"low": 1000, "high": 15000}.get(effort, 5000)


def _budget_to_effort(budget: int) -> str:
    if budget <= 0:
        return "medium"
    if budget < 2000:
        return "low"
    if budget < 8000:
        return "medium"
    return "high"


# Register
registry.register(OAIResponsesDialect())
