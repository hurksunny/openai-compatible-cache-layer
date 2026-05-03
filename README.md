# OpenAI-Compatible Cache Layer

A production-oriented cache layer for OpenAI-compatible `/v1/chat/completions` APIs.

It is designed for self-hosted API gateways such as New API, one-api compatible gateways, or any service that exposes an OpenAI-compatible API.

## What it does

This project has two small services:

1. **Chat cache proxy** (`src/chat-cache-proxy.js`)
   - Listens on port `3200` by default.
   - Receives `/v1/chat/completions` requests.
   - Safely decides whether a request is cacheable.
   - Streams, tools, multimodal, structured output, and complex requests bypass cache and go directly to the upstream API.
   - Simple non-streaming text requests can use the cache service.
   - If the cache service fails, it automatically falls back to the upstream API.

2. **Semantic cache service** (`src/semantic-cache-server.py`)
   - Listens on port `5000` by default.
   - Provides exact cache and optional embedding-based semantic cache.
   - Uses Ollama `/api/embed` with `bge-m3` by default.
   - Defaults to per-API-key cache isolation to avoid cross-user cache leaks.
   - If embedding is unavailable, it skips semantic cache and falls back to the upstream API.

## Architecture

```text
Client / SDK / Cherry Studio / qclaw
        |
        v
Nginx / reverse proxy
        |
        v
chat-cache-proxy :3200
        |\
        | \-- complex / stream / tools / vision --> upstream OpenAI-compatible API :3000
        |
        \---- safe simple text request -----------> semantic-cache-server :5000
                                                     |\
                                                     | \-- cache miss --> upstream OpenAI-compatible API :3000
                                                     |
                                                     \---- embedding --> Ollama bge-m3 /api/embed
```

## Safety policy

The proxy intentionally refuses to cache risky request types:

- `stream: true`
- `tools`, `tool_choice`, `functions`, `function_call`
- multimodal/image requests, including `image_url`, `input_image`, `data:image/...`
- `response_format`
- audio/modalities
- non-plain-text messages
- system/developer/tool contexts unless explicitly allowed by header

The semantic cache is even more conservative:

- only single-turn plain user text is eligible by default
- multi-turn requests are not semantically cached
- long prompts are skipped
- cache scope defaults to `per-key`

## Ports

Suggested local ports:

```text
3000 = upstream OpenAI-compatible API
3200 = chat cache proxy
5000 = exact + semantic cache service
11434 = Ollama embedding service
```

## Quick start

### 1. Run upstream API

Make sure your OpenAI-compatible API is available, for example:

```text
http://127.0.0.1:3000/v1
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Start semantic cache service

```bash
# Windows PowerShell example
$env:BACKEND_URL="http://127.0.0.1:3000/v1"
$env:OLLAMA_EMBED_URL="http://127.0.0.1:11434/api/embed"
$env:OLLAMA_EMBED_MODEL="bge-m3"
python src/semantic-cache-server.py
```

### 4. Start chat cache proxy

```bash
# Windows PowerShell example
$env:NEW_API_BASE_URL="http://127.0.0.1:3000"
$env:CACHE_API_BASE_URL="http://127.0.0.1:5000"
$env:MAX_BODY_BYTES="52428800"
$env:UPSTREAM_TIMEOUT_MS="600000"
node src/chat-cache-proxy.js
```

### 5. Configure Nginx

See [`examples/nginx.conf`](examples/nginx.conf).

Main idea:

```nginx
location = /v1/chat/completions {
    proxy_pass http://127.0.0.1:3200;
    proxy_cache off;
    proxy_buffering off;
}
```

## Headers

### Force bypass cache

```http
X-Skip-GPTCache: true
```

### Request cache explicitly

```http
X-Use-GPTCache: true
```

Explicit cache still respects safety checks. It will not cache tools, vision, stream, or other risky requests.

## Environment variables

### chat-cache-proxy.js

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `3200` | Proxy listen port |
| `NEW_API_BASE_URL` | `http://127.0.0.1:3000` | Upstream API base without `/v1` |
| `CACHE_API_BASE_URL` | `http://127.0.0.1:5000` | Semantic cache service base |
| `MAX_BODY_BYTES` | `2097152` | Max request body. Increase for large multimodal requests. |
| `UPSTREAM_TIMEOUT_MS` | `300000` | Upstream timeout |

### semantic-cache-server.py

| Variable | Default | Description |
| --- | --- | --- |
| `BACKEND_URL` | `http://127.0.0.1:3000/v1` | Upstream API base with `/v1` |
| `LOG_FILE` | `./semantic_cache.log` | Log file path |
| `OLLAMA_EMBED_URL` | `http://127.0.0.1:11434/api/embed` | Ollama embed endpoint |
| `OLLAMA_EMBED_MODEL` | `bge-m3` | Embedding model |
| `OLLAMA_TIMEOUT_SECONDS` | `30` | Embedding request timeout |
| `CACHE_MAX_SIZE` | `2000` | Max exact/semantic cache size |
| `CACHE_TTL_SECONDS` | `43200` | Cache TTL, default 12 hours |
| `SEMANTIC_THRESHOLD` | `0.90` | Cosine similarity threshold |
| `SEMANTIC_MAX_CHARS` | `500` | Max text length for semantic cache eligibility |
| `CACHE_SCOPE` | `per-key` | `per-key` or `global` |
| `PORT` | `5000` | Cache service listen port |

## Recommended settings

For compatibility-first production use:

```text
CACHE_SCOPE=per-key
SEMANTIC_THRESHOLD=0.90
SEMANTIC_MAX_CHARS=500
```

For large clients such as Cherry Studio or agent tools:

```text
MAX_BODY_BYTES=52428800
UPSTREAM_TIMEOUT_MS=600000
```

For very long requests behind Cloudflare, consider a separate DNS-only direct API domain. Cloudflare proxy timeout limits cannot be fully bypassed from Nginx.

## Testing

Health checks:

```bash
curl http://127.0.0.1:3200/health
curl http://127.0.0.1:5000/health
```

Clear cache:

```bash
curl -X POST http://127.0.0.1:5000/cache/clear
```

Simple request through proxy:

```bash
curl http://127.0.0.1:3200/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Say OK only"}],"stream":false}'
```

## License

MIT
