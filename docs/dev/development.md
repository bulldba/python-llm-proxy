# Development Guide

## Prerequisites

- Python 3.11+
- Docker (for container builds)

## Project Structure

```
python-llm-proxy/
├── llm_proxy/
│   ├── __init__.py
│   ├── main.py                          # Application entrypoint
│   ├── config.py                        # Config loading and model lookup
│   ├── proxy/
│   │   ├── __init__.py
│   │   ├── handler.py                   # HTTP handler, routing, streaming
│   │   └── enricher.py                  # System prompt modifications
│   └── translate/
│       ├── __init__.py
│       ├── canonical.py                 # Dialect-neutral canonical types
│       ├── dialect.py                   # Dialect ABC and stream interfaces
│       ├── registry.py                  # Global dialect registry
│       ├── oaichat.py                   # OpenAI Chat Completions dialect
│       ├── oairesponses.py              # OpenAI Responses API dialect
│       ├── claude.py                    # Anthropic Claude Messages dialect
│       └── bedrock.py                   # AWS Bedrock InvokeModel dialect
├── tests/
│   ├── __init__.py
│   ├── test_config.py                   # Config loading tests
│   ├── test_translate.py                # Dialect translation tests
│   └── test_handler.py                  # Handler integration tests
├── config/
│   └── config.example.yaml              # Example configuration
├── docs/                                # Project documentation
├── Dockerfile
└── pyproject.toml
```

## Getting Started

```bash
# Install in development mode with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_translate.py
pytest tests/test_config.py
pytest tests/test_handler.py

# Run locally
llm-proxy --config config/config.yaml
# or
python -m llm_proxy.main --config config/config.yaml
```

## Configuration

Edit `config/config.yaml` to add model mappings. See [Operations Guide](../operate/operations.md) for the full config reference.

## Adding a New Dialect

To add support for a new LLM API dialect (e.g., `gemini`):

1. Create a new module `llm_proxy/translate/gemini.py`.
2. Implement the `Dialect` ABC from `dialect.py`, including:
   - `decode_request` / `encode_request`
   - `decode_response` / `encode_response`
   - `build_upstream_path`
   - `stream_decoder` / `stream_encoder`
3. Call `registry.register(GeminiDialect())` at module level.
4. Import the module in `llm_proxy/main.py` to trigger registration.

## Code Conventions

- Type hints throughout; Python 3.11+ features (union types with `|`, `dataclass`).
- Async/await for all I/O operations (aiohttp).
- `dataclass`-based canonical types for clean, typed data structures.
- Tests use `pytest` with `pytest-asyncio` and `pytest-aiohttp` for async handler tests.
- Each dialect module is self-contained and self-registering.
