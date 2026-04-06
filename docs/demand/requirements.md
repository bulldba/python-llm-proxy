# Requirements

## Functional Requirements

### FR-1: Multi-Dialect Proxying

The system must support proxying requests to LLM endpoints using different API dialects:

- **OpenAI Chat Completions** (`openai-chat`): requests to `/v1/chat/completions`
- **OpenAI Responses** (`openai-responses`): requests to `/v1/responses`
- **Anthropic Claude Messages** (`claude`): requests to `/v1/messages`
- **AWS Bedrock InvokeModel** (`bedrock`): requests to `/model/<model>/invoke`

Clients direct traffic to the appropriate `frontend_base_url` path prefix.

### FR-2: Model Name Mapping

The system must maintain a mapping from **frontend model names** (client-facing) to **backend model names** (upstream).

- Clients send requests using the frontend model name.
- The proxy rewrites the `model` field in the request body to the backend model name before forwarding.
- All other request fields are preserved unchanged.

Example: client sends `"model": "gpt-4-proxy"` → proxy forwards `"model": "gpt-4"`.

### FR-3: Auth Token Management

The system must manage authentication tokens per model:

- If a model has `backend_api_key` configured, the proxy **replaces** the client's token with the configured token.
- If no `backend_api_key` is configured, the proxy **passes through** the client's token unchanged.
- The auth header name and token prefix are configurable per model via `backend_auth_header` and `backend_auth_schema`.

### FR-4: API Format Translation

When both `frontend_dialect` and `backend_dialect` are configured, the system must translate between API formats:

- Decode the incoming request into a dialect-neutral canonical format.
- Re-encode it into the upstream dialect's format.
- Decode the upstream response back to canonical.
- Re-encode the response into the client's dialect format.

This enables using any LLM from any client regardless of API format differences.

### FR-5: System Prompt Enrichment

The system must support modifying the system prompt before forwarding:

- **Text replacements**: configurable old→new substitutions via `system_replacements`.
- **Static append**: append fixed text via `system_append`.
- **Progress injection**: when `inject_progress` is enabled, automatically inject a session progress summary (completed operations, inferred working directory, current task) into the system prompt.

### FR-6: SSE Streaming Support

The system must support streaming responses (Server-Sent Events):

- Response events are decoded, translated, and flushed to the client as they arrive from upstream.
- For translation mode, streaming happens event-by-event with no full-response buffering.
- AWS Bedrock EventStream binary framing is supported for the bedrock dialect.

### FR-7: YAML Configuration

The system must be configurable via a YAML file at startup:

- Server port
- Model mappings with all frontend/backend fields, dialect settings, and system prompt modifications.

### FR-8: Health Check Endpoint

The system must expose a `/healthz` HTTP endpoint that returns `200 OK` for liveness and readiness probes.

## Non-Functional Requirements

### NFR-1: Performance

- Must not introduce significant latency beyond network round-trip.
- Streaming responses must be forwarded with minimal buffering overhead.
- Async I/O (aiohttp) enables efficient handling of concurrent connections.

### NFR-2: Container-Ready

- Must be deployable as a Docker container.
- Must expose health check endpoints for liveness/readiness probes.

### NFR-3: Security

- Proxy itself does not require authentication (auth is managed per upstream model).
- Sensitive tokens in config should be managed via environment variables or secrets in production.
