"""Main HTTP proxy handler using aiohttp."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import aiohttp
from aiohttp import web

from ..config import Config, ModelConfig
from ..translate import registry
from .enricher import apply_system_mods

logger = logging.getLogger("llm-proxy")

# Headers to skip when copying
_HOP_BY_HOP = frozenset(["content-length", "host", "connection",
                          "transfer-encoding", "accept-encoding"])
_SKIP_RESPONSE = frozenset(["connection", "keep-alive", "transfer-encoding", "upgrade"])


class Handler:
    def __init__(self, cfg: Config):
        self.config = cfg
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    def routes(self, base_url: str) -> list[web.RouteDef]:
        """Return route definitions for a given frontend base URL."""
        pattern = base_url + "/{path:.*}"
        return [web.route("*", pattern, self._make_handler(base_url))]

    def _make_handler(self, mapped_base_url: str):
        async def handle(request: web.Request) -> web.StreamResponse:
            start = time.monotonic()
            body = await request.read()
            logger.info("→ %s %s (%d bytes)", request.method, request.path, len(body))

            # Parse model name
            try:
                model_name = _parse_model_name(body)
            except ValueError as e:
                return web.Response(text=str(e), status=400)

            model_cfg = self.config.find_model(mapped_base_url, model_name)
            if model_cfg is None:
                return web.Response(text=f"model not found: {model_name}", status=404)

            if model_cfg.frontend_dialect and model_cfg.backend_dialect:
                logger.info("  mode=translation %s → %s", model_cfg.frontend_dialect, model_cfg.backend_dialect)
                return await self._handle_translated(request, body, model_cfg, mapped_base_url, start)

            logger.info("  mode=proxy (passthrough)")
            return await self._handle_passthrough(request, body, model_cfg, mapped_base_url, start)

        return handle

    async def _handle_passthrough(self, request: web.Request, body: bytes,
                                  model_cfg: ModelConfig, mapped_base_url: str,
                                  start: float) -> web.StreamResponse:
        new_body = _rewrite_model_name(body, model_cfg.backend_model_name)
        upstream_path = request.path.removeprefix(mapped_base_url)
        upstream_url = model_cfg.backend_base_url.rstrip("/") + upstream_path
        if request.query_string:
            upstream_url += "?" + request.query_string

        headers = _copy_request_headers(request.headers, model_cfg)
        headers["Content-Length"] = str(len(new_body))

        session = await self._get_session()
        try:
            async with session.request(request.method, upstream_url,
                                       data=new_body, headers=headers) as resp:
                logger.info("  ← upstream status=%d elapsed=%.3fs", resp.status, time.monotonic() - start)
                out = web.StreamResponse(status=resp.status)
                for k, v in resp.headers.items():
                    if k.lower() not in _SKIP_RESPONSE:
                        out.headers[k] = v
                await out.prepare(request)
                async for chunk in resp.content.iter_any():
                    await out.write(chunk)
                await out.write_eof()
                return out
        except aiohttp.ClientError as e:
            logger.error("  upstream error: %s", e)
            return web.Response(text="upstream error", status=502)

    async def _handle_translated(self, request: web.Request, body: bytes,
                                 model_cfg: ModelConfig, mapped_base_url: str,
                                 start: float) -> web.StreamResponse:
        try:
            in_dialect = registry.get(model_cfg.frontend_dialect)
            up_dialect = registry.get(model_cfg.backend_dialect)
        except ValueError as e:
            return web.Response(text=f"configuration error: {e}", status=500)

        try:
            can_req = in_dialect.decode_request(body)
        except Exception as e:
            return web.Response(text=f"invalid request: {e}", status=400)

        logger.info("  canonical: messages=%d stream=%s tools=%d",
                     len(can_req.messages), can_req.stream, len(can_req.tools))
        can_req.model = model_cfg.backend_model_name
        can_req.system = apply_system_mods(can_req.system, model_cfg, can_req.messages)

        try:
            up_body, extra_headers = up_dialect.encode_request(can_req)
        except Exception as e:
            return web.Response(text="internal server error", status=500)

        upstream_path = up_dialect.build_upstream_path(
            request.path, mapped_base_url, model_cfg.backend_model_name, can_req.stream)
        upstream_url = model_cfg.backend_base_url.rstrip("/") + upstream_path
        logger.info("  → upstream: %s %s", request.method, upstream_url)

        headers = _copy_request_headers(request.headers, model_cfg)
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(up_body))
        headers.update(extra_headers)

        session = await self._get_session()
        try:
            async with session.request(request.method, upstream_url,
                                       data=up_body, headers=headers) as resp:
                logger.info("  ← upstream status=%d elapsed=%.3fs", resp.status, time.monotonic() - start)

                if resp.status >= 400:
                    resp_body = await resp.read()
                    out = web.Response(body=resp_body, status=resp.status)
                    for k, v in resp.headers.items():
                        if k.lower() not in _SKIP_RESPONSE:
                            out.headers[k] = v
                    return out

                if can_req.stream:
                    return await self._stream_translated(
                        request, resp, up_dialect, in_dialect, model_cfg, start)

                resp_body = await resp.read()
                try:
                    can_resp = up_dialect.decode_response(resp_body)
                except Exception:
                    logger.warning("  decode upstream response failed, forwarding raw")
                    out = web.Response(body=resp_body, status=resp.status)
                    for k, v in resp.headers.items():
                        if k.lower() not in _SKIP_RESPONSE:
                            out.headers[k] = v
                    return out

                out_body = in_dialect.encode_response(can_resp, model_cfg.frontend_model_name)
                logger.info("  → client (%d bytes) elapsed=%.3fs", len(out_body), time.monotonic() - start)
                return web.Response(body=out_body, content_type="application/json")

        except aiohttp.ClientError as e:
            logger.error("  upstream error: %s", e)
            return web.Response(text="upstream error", status=502)

    async def _stream_translated(self, request, resp, up_dialect, in_dialect,
                                 model_cfg, start):
        logger.info("  streaming response → client (dialect=%s)", model_cfg.frontend_dialect)
        out = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        await out.prepare(request)

        decoder = up_dialect.stream_decoder(resp.content)
        encoder = in_dialect.stream_encoder(out, model_cfg.frontend_model_name)
        event_count = 0
        while True:
            event = await decoder.next()
            if event is None:
                await encoder.flush()
                break
            logger.debug("  stream event #%d type=%s", event_count, event.type)
            await encoder.write(event)
            event_count += 1
        logger.info("  stream done: %d events elapsed=%.3fs", event_count, time.monotonic() - start)
        await out.write_eof()
        return out


# ---- Helpers ----

def _parse_model_name(body: bytes) -> str:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as e:
        raise ValueError(f"parse request body: {e}")
    model = payload.get("model", "")
    if not model:
        raise ValueError("model field is required")
    return model


def _rewrite_model_name(body: bytes, backend_model: str) -> bytes:
    if not body:
        return body
    try:
        payload = json.loads(body)
        payload["model"] = backend_model
        return json.dumps(payload).encode()
    except json.JSONDecodeError:
        return body


def _copy_request_headers(src_headers: Any, model_cfg: ModelConfig) -> dict[str, str]:
    skip_auth = set()
    if model_cfg.backend_api_key:
        skip_auth = {"authorization", "x-api-key"}
        if model_cfg.backend_auth_header:
            skip_auth.add(model_cfg.backend_auth_header.lower())

    headers: dict[str, str] = {}
    for k, v in src_headers.items():
        if k.lower() in _HOP_BY_HOP:
            continue
        if k.lower() in skip_auth:
            continue
        headers[k] = v

    if model_cfg.backend_api_key:
        token = model_cfg.backend_api_key
        if model_cfg.backend_auth_schema:
            token = f"{model_cfg.backend_auth_schema} {token}"
        if model_cfg.backend_auth_header:
            headers[model_cfg.backend_auth_header] = token

    return headers
