"""LLM Proxy server entry point."""

from __future__ import annotations

import argparse
import logging

from aiohttp import web

from .config import load
from .proxy.handler import Handler

# Register all dialects
from .translate import oaichat as _oaichat  # noqa: F401
from .translate import claude as _claude  # noqa: F401
from .translate import bedrock as _bedrock  # noqa: F401
from .translate import oairesponses as _oairesponses  # noqa: F401

logger = logging.getLogger("llm-proxy")


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM Proxy")
    parser.add_argument("--config", default="config/config.yaml", help="path to config file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    cfg = load(args.config)
    logger.info("loaded %d model(s):", len(cfg.models))
    for m in cfg.models:
        if m.frontend_dialect and m.backend_dialect:
            logger.info("  [translation] mapped=%s source=%s %s→%s upstream=%s",
                        m.frontend_model_name, m.backend_model_name,
                        m.frontend_dialect, m.backend_dialect, m.backend_base_url)
        else:
            logger.info("  [proxy] mapped=%s source=%s upstream=%s",
                        m.frontend_model_name, m.backend_model_name, m.backend_base_url)

    handler = Handler(cfg)
    app = web.Application()

    for base_url in cfg.unique_frontend_base_urls():
        app.router.add_routes(handler.routes(base_url))
        logger.info("registered route: %s/", base_url)

    async def healthz(request: web.Request) -> web.Response:
        return web.Response(text="ok")

    app.router.add_get("/healthz", healthz)

    async def on_cleanup(app: web.Application) -> None:
        await handler.close()

    app.on_cleanup.append(on_cleanup)

    logger.info("llm-proxy listening on :%d", cfg.port)
    web.run_app(app, port=cfg.port, print=None)


if __name__ == "__main__":
    main()
