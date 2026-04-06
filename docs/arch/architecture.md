# Architecture

## System Overview

```
Client
  │
  │  POST /openai/v1/chat/completions
  │  Authorization: Bearer <client-token>
  │  {"model": "gpt-4-proxy", ...}
  │
  ▼
┌──────────────────────────────────────────┐
│              LLM Proxy (aiohttp)         │
│                                          │
│  ┌─────────┐   ┌──────────────────────┐  │
│  │ Router  │──▶│      Handler         │  │
│  └─────────┘   └──────────┬───────────┘  │
│                            │             │
│              ┌─────────────▼──────────┐  │
│              │   Translation Layer    │  │
│              │  Decode → Canonical    │  │
│              │  Enricher (sys mods)   │  │
│              │  Canonical → Encode    │  │
│              └─────────────┬──────────┘  │
│                            │             │
│              ┌─────────────▼──────────┐  │
│              │   Request Rewriter     │  │
│              │  - model name          │  │
│              │  - auth token          │  │
│              │  - headers             │  │
│              └─────────────┬──────────┘  │
└────────────────────────────┼─────────────┘
                             │
                             │  POST /v1/messages
                             │  x-api-key: <config-token>
                             │  {"model": "claude-3-5-sonnet", ...}
                             ▼
                      Upstream LLM API
                   (OpenAI / Claude / Bedrock)
```

## Components

### Entry Point (`llm_proxy/main.py`)

Sets up the aiohttp web application and routes:

- Loads YAML config via `llm_proxy.config.load()`.
- Registers all dialect modules (oaichat, claude, bedrock, oairesponses) via imports.
- Creates `Handler` and registers routes dynamically per unique `frontend_base_url`.
- Serves `/healthz` health check endpoint.

### Handler (`llm_proxy/proxy/handler.py`)

Orchestrates the proxy flow for each request:

1. Read and buffer the request body.
2. Extract the `model` field from the JSON body.
3. Look up the model config by `frontend_base_url` + model name.
4. Route to translation mode or passthrough mode.
5. For passthrough: rewrite model name, manage auth headers, forward to upstream, stream response back.
6. For translation: decode → canonical → enrich system prompt → encode → forward → decode response → encode response.

### Enricher (`llm_proxy/proxy/enricher.py`)

Applies system prompt modifications before forwarding to upstream:

- **Text replacements**: old→new substitutions from `system_replacements` config.
- **Static append**: appends `system_append` text to the system prompt.
- **Progress injection**: when `inject_progress` is enabled, scans message history to build a compact status block including completed tool operations, inferred working directory, and current task.

### Config (`llm_proxy/config.py`)

Loads and parses the YAML config file. Provides:

- `Config.find_model(frontend_base_url, model_name)` for model lookup.
- `Config.unique_frontend_base_urls()` for dynamic route registration.

### Translation Layer (`llm_proxy/translate/`)

#### Canonical Types (`canonical.py`)

Dialect-neutral data structures used as the intermediate representation:

- `Request` / `Response`: top-level request/response containers.
- `Message`: a conversation turn with `Role` and a list of `Block`s.
- `Block` types: `TextBlock`, `ImageBlock`, `DocumentBlock`, `ThinkingBlock`, `ToolUseBlock`, `ToolResultBlock`.
- `StreamEvent`: a single event in a streaming response.
- `Tool`, `ToolChoice`, `ThinkingConfig`, `TokenUsage`: supporting types.

#### Dialect Interface (`dialect.py`)

Abstract base class `Dialect` with methods:

- `decode_request(body) → Request`
- `encode_request(req) → (body, extra_headers)`
- `build_upstream_path(incoming_path, mapped_base_url, model, stream) → str`
- `decode_response(body) → Response`
- `encode_response(resp, client_model) → bytes`
- `stream_decoder(reader) → StreamDecoder`
- `stream_encoder(response, client_model) → StreamEncoder`

#### Registry (`registry.py`)

Global dialect registry. Each dialect module calls `registry.register()` at import time.

#### Dialect Implementations

| Module | Dialect ID | API |
|--------|-----------|-----|
| `oaichat.py` | `openai-chat` | OpenAI Chat Completions |
| `oairesponses.py` | `openai-responses` | OpenAI Responses API |
| `claude.py` | `claude` | Anthropic Claude Messages |
| `bedrock.py` | `bedrock` | AWS Bedrock InvokeModel |

## Data Flow

### Proxy Mode (no translation)

```
Client → Proxy: POST /openai/v1/chat/completions, body={"model":"gpt-4-proxy",...}
Proxy: read body, parse model="gpt-4-proxy"
Proxy: lookup config → backend_model_name="gpt-4", backend_base_url="https://api.openai.com"
Proxy: rewrite body → {"model":"gpt-4",...}, set Authorization: Bearer sk-...
Proxy → Upstream: POST https://api.openai.com/v1/chat/completions
Upstream → Proxy: 200 OK, {"choices":[...]}
Proxy → Client: 200 OK, {"choices":[...]}
```

### Translation Mode (e.g., OpenAI Chat → Claude)

```
Client → Proxy: POST /openai-compat/v1/chat/completions (OpenAI Chat format)
Proxy: decode via openai-chat dialect → canonical Request
Proxy: apply system mods (replacements, append, progress)
Proxy: encode via claude dialect → Claude Messages format + anthropic-version header
Proxy → Upstream: POST https://api.anthropic.com/messages
Upstream → Proxy: Claude response
Proxy: decode via claude dialect → canonical Response
Proxy: encode via openai-chat dialect → OpenAI Chat format
Proxy → Client: {"choices":[...]}
```

### Streaming Translation

```
Client → Proxy: POST (stream=true)
Proxy → Upstream: (translated request)
Upstream → Proxy: streaming events (SSE or EventStream)
  For each event:
    StreamDecoder.next() → canonical StreamEvent
    StreamEncoder.write(event) → client-format SSE
Proxy → Client: (each event flushed immediately)
```

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| aiohttp async framework | Native async I/O for efficient streaming and concurrent connections |
| Canonical intermediate format | Enables N×M dialect combinations with N+M implementations |
| Per-event streaming | No full-response buffering; low latency for SSE |
| Config-driven dynamic routing | Routes registered at startup from config; no hardcoded paths |
| Config token overrides client token | Centralized credential management without client changes |
| Dialect registration via module import | Each dialect self-registers; adding a new one requires only a new module + import |
| Dataclass-based types | Clean, typed data structures with minimal boilerplate |
