# Operations Guide

## Configuration Reference

The proxy is configured via a YAML file (default: `config/config.yaml`).

```yaml
server:
  port: 8080                # HTTP listening port (default: 8080)

models:
  - frontend_model_name: gpt-4-proxy          # Name clients use in the "model" field
    frontend_base_url: /openai                 # Route prefix (must start with "/")
    frontend_dialect: ""                       # Client API format (for translation)
    backend_model_name: gpt-4                  # Actual model name sent to upstream
    backend_base_url: https://api.openai.com   # Upstream base URL
    backend_api_key: ""                        # If empty, client token is passed through
    backend_auth_header: Authorization         # Header name for auth token
    backend_auth_schema: Bearer                # Token prefix; empty = raw token
    backend_dialect: ""                        # Upstream API format (for translation)
    system_replacements: {}                    # old→new text substitutions on system prompt
    system_append: ""                          # Text appended to system prompt
    inject_progress: false                     # Inject session progress summary
```

### Dialect Values

| Dialect ID | API | Upstream Path |
|---|---|---|
| `openai-chat` | Chat Completions | `/chat/completions` |
| `openai-responses` | Responses API | `/responses` |
| `claude` | Claude Messages | `/messages` |
| `bedrock` | AWS Bedrock InvokeModel | `/model/<model>/invoke` |

### Auth Token Behavior

| `backend_api_key` in config | Behavior |
|------------------------------|----------|
| Set (non-empty) | Proxy replaces client token with configured token; strips all client auth headers |
| Not set (empty) | Proxy passes all client headers through unchanged |

## Client Usage

### OpenAI-compatible Endpoint (Proxy Mode)

```bash
curl http://localhost:8080/openai/v1/chat/completions \
  -H "Authorization: Bearer <your-token>" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4-proxy", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Claude Endpoint (Proxy Mode)

```bash
curl http://localhost:8080/claude/v1/messages \
  -H "x-api-key: <your-token>" \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-proxy", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 100}'
```

### Translation Mode (OpenAI Client → Claude Backend)

```bash
curl http://localhost:8080/openai-compat/v1/chat/completions \
  -H "Authorization: Bearer <your-token>" \
  -H "Content-Type: application/json" \
  -d '{"model": "claude-via-openai", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Streaming (SSE)

Add `"stream": true` to the request body. The proxy forwards/translates events as they arrive from upstream.

```bash
curl http://localhost:8080/openai/v1/chat/completions \
  -H "Authorization: Bearer <your-token>" \
  -H "Content-Type: application/json" \
  -N \
  -d '{"model": "gpt-4-proxy", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

## Error Reference

| HTTP Status | Cause |
|-------------|-------|
| 400 Bad Request | Request body is not valid JSON, or missing `model` field |
| 404 Not Found | `model` value in the request is not in the proxy config for the given route |
| 500 Internal Server Error | Unknown dialect configured, or encoding/decoding error |
| 502 Bad Gateway | Upstream endpoint is unreachable or returned a connection error |
| Upstream status | All upstream 4xx/5xx status codes are forwarded as-is |

## Logging

The proxy logs to stdout using Python's standard `logging` module. Log lines include timestamp and logger name:

```
2024-01-15 10:00:00 llm-proxy loaded 3 model(s):
2024-01-15 10:00:00 llm-proxy   [translation] mapped=claude-via-openai source=claude-3-5-sonnet openai-chat→claude upstream=https://api.anthropic.com
2024-01-15 10:00:00 llm-proxy llm-proxy listening on :8080
2024-01-15 10:00:05 llm-proxy → POST /openai/v1/chat/completions (128 bytes)
2024-01-15 10:00:05 llm-proxy   mode=translation openai-chat → claude
2024-01-15 10:00:06 llm-proxy   ← upstream status=200 elapsed=0.523s
```

## Troubleshooting

**404 on valid model name**: verify the `frontend_base_url` in the config matches the path prefix used in the request URL.

**Upstream receives wrong token**: check if `backend_api_key` is accidentally set in config. Remove or empty it to enable passthrough.

**Streaming not working**: ensure the client does not set `Accept-Encoding: gzip` (which would cause buffering). The proxy forwards `Content-Type: text/event-stream` from upstream.

**Translation errors**: check that both `frontend_dialect` and `backend_dialect` are set to valid dialect IDs. Available: `openai-chat`, `openai-responses`, `claude`, `bedrock`.

**System prompt not modified**: verify `system_replacements`, `system_append`, or `inject_progress` are set on the correct model config entry.
