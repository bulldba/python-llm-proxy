"""Dialect-neutral canonical types for LLM request/response translation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class StopReason(str, Enum):
    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    TOOL_USE = "tool_use"
    STOP = "stop"


class StreamEventType(IntEnum):
    TEXT_DELTA = 0
    THINKING_DELTA = 1
    TOOL_USE_START = 2
    TOOL_ARGS_DELTA = 3
    DONE = 4

    def __str__(self) -> str:
        return {
            0: "text_delta", 1: "thinking_delta", 2: "tool_use_start",
            3: "tool_args_delta", 4: "done",
        }.get(self.value, "unknown")


# ---- Block types ----

@dataclass
class TextBlock:
    text: str

@dataclass
class ImageBlock:
    mime_type: str = ""
    data: str = ""  # base64
    url: str = ""

@dataclass
class DocumentBlock:
    mime_type: str = ""
    data: str = ""


@dataclass
class ThinkingBlock:
    content: str = ""
    signature: str = ""
    is_summary: bool = False


@dataclass
class ToolUseBlock:
    id: str = ""
    name: str = ""
    input: Any = None


@dataclass
class ToolResultBlock:
    tool_use_id: str = ""
    tool_name: str = ""
    blocks: list = field(default_factory=list)
    is_error: bool = False


Block = TextBlock | ImageBlock | DocumentBlock | ThinkingBlock | ToolUseBlock | ToolResultBlock


# ---- Tool / ToolChoice / ThinkingConfig ----

@dataclass
class Tool:
    name: str = ""
    description: str = ""
    parameters: Any = None


@dataclass
class ToolChoice:
    type: str = ""  # auto, any, none, tool
    name: str = ""


@dataclass
class ThinkingConfig:
    enabled: bool = False
    budget_tokens: int = 0


# ---- Message ----

@dataclass
class Message:
    role: Role = Role.USER
    blocks: list[Block] = field(default_factory=list)


# ---- TokenUsage ----

@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0


# ---- Request / Response ----

@dataclass
class Request:
    model: str = ""
    system: str = ""
    messages: list[Message] = field(default_factory=list)
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False
    tools: list[Tool] = field(default_factory=list)
    tool_choice: ToolChoice | None = None
    thinking: ThinkingConfig | None = None


@dataclass
class Response:
    id: str = ""
    model: str = ""
    stop_reason: StopReason = StopReason.END_TURN
    blocks: list[Block] = field(default_factory=list)
    usage: TokenUsage | None = None


@dataclass
class StreamEvent:
    type: StreamEventType = StreamEventType.TEXT_DELTA
    text_delta: str = ""
    thinking_delta: str = ""
    tool_use_id: str = ""
    tool_name: str = ""
    tool_args_delta: str = ""
    thought_signature: str = ""
    stop_reason: StopReason = StopReason.END_TURN
    usage: TokenUsage | None = None
