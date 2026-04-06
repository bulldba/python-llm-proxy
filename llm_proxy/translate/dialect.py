"""Dialect interface and stream encoder/decoder protocols."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator

from aiohttp import web

from .canonical import Request, Response, StreamEvent


class StreamDecoder(ABC):
    """Reads canonical events from an upstream streaming response."""

    @abstractmethod
    async def next(self) -> StreamEvent | None:
        """Return next event, or None when stream ends."""


class StreamEncoder(ABC):
    """Writes canonical events to a downstream response."""

    @abstractmethod
    async def write(self, event: StreamEvent) -> None: ...

    @abstractmethod
    async def flush(self) -> None: ...


class Dialect(ABC):
    """Encapsulates encoding/decoding for a specific LLM API format."""

    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def decode_request(self, body: bytes) -> Request: ...

    @abstractmethod
    def encode_request(self, req: Request) -> tuple[bytes, dict[str, str]]:
        """Returns (body, extra_headers)."""

    @abstractmethod
    def build_upstream_path(self, incoming_path: str, mapped_base_url: str,
                            model: str, stream: bool) -> str: ...

    @abstractmethod
    def decode_response(self, body: bytes) -> Response: ...

    @abstractmethod
    def encode_response(self, resp: Response, client_model: str) -> bytes: ...

    @abstractmethod
    def stream_decoder(self, reader: Any) -> StreamDecoder: ...

    @abstractmethod
    def stream_encoder(self, response: web.StreamResponse,
                       client_model: str) -> StreamEncoder: ...
