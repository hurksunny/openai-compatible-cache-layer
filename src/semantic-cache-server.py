from flask import Flask, request, jsonify
from waitress import serve
import hashlib
import json
import math
import os
import time
import requests
from collections import OrderedDict

app = Flask(__name__)

# ===== Core config =====
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:3000/v1")
LOG_FILE = os.getenv("LOG_FILE", os.path.abspath("semantic_cache.log"))

# Ollama bge-m3 embedding service on local PC via Tailscale.
OLLAMA_EMBED_URL = os.getenv("OLLAMA_EMBED_URL", "http://127.0.0.1:11434/api/embed")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "30"))

# Cache config.
CACHE_MAX_SIZE = int(os.getenv("CACHE_MAX_SIZE", "2000"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", str(60 * 60 * 12)))  # 12 hours

# Semantic threshold: higher = safer but fewer hits.
SEMANTIC_THRESHOLD = float(os.getenv("SEMANTIC_THRESHOLD", "0.90"))
SEMANTIC_MAX_CHARS = int(os.getenv("SEMANTIC_MAX_CHARS", "500"))

# Auth/cache scope:
# - per-key: safest. Cache is isolated by API key hash. Invalid keys cannot read cached valid responses.
# - global: cross-user cache, higher hit rate, less privacy/security. Not recommended unless you know what you're doing.
CACHE_SCOPE = os.getenv("CACHE_SCOPE", "per-key").lower()

# key -> (created_at, response)
EXACT_CACHE = OrderedDict()

# semantic_bucket -> list[item]
# item = {created_at, text, vector, response, exact_key}
SEMANTIC_CACHE = OrderedDict()


def now_ts():
    return int(time.time())


def log_request(text, status="PROCESSED"):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    short = str(text or "")[:180] + ("..." if len(str(text or "")) > 180 else "")
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{timestamp} | {status} | {short}\n")


def get_api_key_from_request():
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth.replace("Bearer ", "", 1).strip()
    return ""


def auth_scope_hash():
    if CACHE_SCOPE == "global":
        return "global"

    api_key = get_api_key_from_request()
    if not api_key:
        return "no-auth"

    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:24]


def normalize_for_exact_cache(data):
    """Only include fields that materially affect output."""
    return {
        "scope": auth_scope_hash(),
        "model": data.get("model", ""),
        "messages": data.get("messages", []),
        "temperature": data.get("temperature", 1),
        "top_p": data.get("top_p", None),
        "max_tokens": data.get("max_tokens", None),
        "presence_penalty": data.get("presence_penalty", None),
        "frequency_penalty": data.get("frequency_penalty", None),
        "stop": data.get("stop", None),
        "seed": data.get("seed", None),
    }


def make_exact_key(data):
    raw = json.dumps(normalize_for_exact_cache(data), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_exact(key):
    item = EXACT_CACHE.get(key)
    if not item:
        return None

    created_at, value = item
    if now_ts() - created_at > CACHE_TTL_SECONDS:
        EXACT_CACHE.pop(key, None)
        return None

    EXACT_CACHE.move_to_end(key)
    return value


def set_exact(key, value):
    EXACT_CACHE[key] = (now_ts(), value)
    EXACT_CACHE.move_to_end(key)
    while len(EXACT_CACHE) > CACHE_MAX_SIZE:
        EXACT_CACHE.popitem(last=False)


def extract_query_text(data):
    messages = data.get("messages", [])
    parts = []

    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.append(json.dumps(content, ensure_ascii=False))

    return "\n".join(parts)


def is_unsafe_request(data):
    """Requests that must never be cached semantically."""
    if data.get("stream") is True:
        return True
    if data.get("tools") or data.get("tool_choice"):
        return True
    if data.get("functions") or data.get("function_call"):
        return True
    if data.get("response_format"):
        return True
    if data.get("modalities") or data.get("audio"):
        return True

    text = json.dumps(data.get("messages", []), ensure_ascii=False).lower()
    if "image_url" in text or "input_image" in text or "data:image/" in text:
        return True

    return False


def get_single_user_text_for_semantic(data):
    """
    Semantic cache is deliberately conservative:
    only single-turn plain user text is eligible.

    Multi-turn, system/developer/tool context, tools, vision, stream, and long text are not semantically cached.
    """
    if is_unsafe_request(data):
        return None

    messages = data.get("messages", [])
    if len(messages) != 1:
        return None

    m = messages[0]
    if m.get("role") != "user" or not isinstance(m.get("content"), str):
        return None

    text = " ".join(m.get("content", "").strip().split())
    if not text or len(text) > SEMANTIC_MAX_CHARS:
        return None

    return text


def semantic_bucket_for(data):
    bucket = {
        "scope": auth_scope_hash(),
        "model": data.get("model", ""),
        "temperature": data.get("temperature", 1),
        "top_p": data.get("top_p", None),
        "max_tokens": data.get("max_tokens", None),
        "seed": data.get("seed", None),
    }
    raw = json.dumps(bucket, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def embed_text(text):
    """Return embedding list or None. Embedding failure must not break chat service."""
    try:
        resp = requests.post(
            OLLAMA_EMBED_URL,
            json={"model": OLLAMA_EMBED_MODEL, "input": text},
            timeout=OLLAMA_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        data = resp.json()

        # Ollama /api/embed format: {"embeddings": [[...]], ...}
        if isinstance(data.get("embeddings"), list) and data["embeddings"]:
            vec = data["embeddings"][0]
            if isinstance(vec, list) and vec:
                return [float(x) for x in vec]

        # Older /api/embeddings-like fallback if endpoint is changed later.
        if isinstance(data.get("embedding"), list) and data["embedding"]:
            return [float(x) for x in data["embedding"]]

        log_request(text, f"EMBED_BAD_RESPONSE: {str(data)[:200]}")
        return None
    except Exception as e:
        log_request(text, f"EMBED_ERROR: {e}")
        return None


def prune_semantic_bucket(bucket):
    items = SEMANTIC_CACHE.get(bucket, [])
    now = now_ts()
    items = [x for x in items if now - x["created_at"] <= CACHE_TTL_SECONDS]
    if len(items) > CACHE_MAX_SIZE:
        items = items[-CACHE_MAX_SIZE:]

    if items:
        SEMANTIC_CACHE[bucket] = items
    else:
        SEMANTIC_CACHE.pop(bucket, None)


def get_semantic(data):
    text = get_single_user_text_for_semantic(data)
    if not text:
        return None, None, "not_eligible"

    vec = embed_text(text)
    if not vec:
        return None, None, "embedding_unavailable"

    bucket = semantic_bucket_for(data)
    prune_semantic_bucket(bucket)
    items = SEMANTIC_CACHE.get(bucket, [])
    if not items:
        return None, 0.0, "empty_bucket"

    best = None
    best_score = 0.0
    for item in items:
        score = cosine(vec, item["vector"])
        if score > best_score:
            best_score = score
            best = item

    if best and best_score >= SEMANTIC_THRESHOLD:
        return best["response"], best_score, "hit"

    return None, best_score, "below_threshold"


def set_semantic(data, exact_key, response):
    text = get_single_user_text_for_semantic(data)
    if not text:
        return False

    vec = embed_text(text)
    if not vec:
        return False

    bucket = semantic_bucket_for(data)
    item = {
        "created_at": now_ts(),
        "text": text,
        "vector": vec,
        "response": response,
        "exact_key": exact_key,
    }
    SEMANTIC_CACHE.setdefault(bucket, []).append(item)
    prune_semantic_bucket(bucket)
    return True


def forward_to_backend(data, query_text, cache_status="MISS"):
    auth = request.headers.get("Authorization", "")

    headers = {"Content-Type": "application/json"}
    if auth:
        headers["Authorization"] = auth

    try:
        resp = requests.post(
            f"{BACKEND_URL}/chat/completions",
            headers=headers,
            json=data,
            timeout=300,
        )

        try:
            payload = resp.json()
        except Exception:
            payload = {
                "error": "Backend returned non-JSON",
                "status_code": resp.status_code,
                "text": resp.text[:500],
            }

        if resp.status_code == 200:
            log_request(query_text, cache_status)
        else:
            log_request(query_text, f"BACKEND_{resp.status_code}: {payload}")

        return payload, resp.status_code

    except Exception as e:
        log_request(query_text, f"ERROR: {e}")
        return {"error": "Backend request failed", "detail": str(e)}, 502


@app.route("/", methods=["GET"])
def root():
    semantic_items = sum(len(v) for v in SEMANTIC_CACHE.values())
    return jsonify({
        "ok": True,
        "service": "exact-plus-bge-m3-semantic-chat-cache",
        "backend": BACKEND_URL,
        "ollama_embed_url": OLLAMA_EMBED_URL,
        "ollama_embed_model": OLLAMA_EMBED_MODEL,
        "cache_scope": CACHE_SCOPE,
        "exact_cache_size": len(EXACT_CACHE),
        "semantic_cache_buckets": len(SEMANTIC_CACHE),
        "semantic_cache_items": semantic_items,
        "ttl_seconds": CACHE_TTL_SECONDS,
        "semantic_threshold": SEMANTIC_THRESHOLD,
        "semantic_max_chars": SEMANTIC_MAX_CHARS,
    })


@app.route("/health", methods=["GET"])
def health():
    return root()


@app.route("/cache/clear", methods=["POST"])
def clear_cache():
    EXACT_CACHE.clear()
    SEMANTIC_CACHE.clear()
    return jsonify({"ok": True, "cleared": True})


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    try:
        data = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": "Invalid JSON", "detail": str(e)}), 400

    query_text = extract_query_text(data)

    # Complex requests are not cached here. 3200 should normally bypass 5000 for these too.
    if is_unsafe_request(data):
        payload, status = forward_to_backend(data, query_text, cache_status="BYPASS_UNSAFE")
        return jsonify(payload), status

    exact_key = make_exact_key(data)

    cached = get_exact(exact_key)
    if cached is not None:
        log_request(query_text, "HIT_EXACT")
        return jsonify(cached)

    semantic_cached, score, reason = get_semantic(data)
    if semantic_cached is not None:
        log_request(query_text, f"HIT_SEMANTIC score={score:.4f}")
        return jsonify(semantic_cached)

    payload, status = forward_to_backend(data, query_text, cache_status=f"MISS semantic={reason} score={score if score is not None else 0:.4f}")

    if status == 200:
        set_exact(exact_key, payload)
        stored = set_semantic(data, exact_key, payload)
        if not stored:
            log_request(query_text, "SEMANTIC_STORE_SKIPPED")

    return jsonify(payload), status


if __name__ == "__main__":
    print("Exact + bge-m3 semantic chat cache started. Logging to", LOG_FILE)
    print("Backend:", BACKEND_URL)
    print("Ollama embed:", OLLAMA_EMBED_URL, OLLAMA_EMBED_MODEL)
    print("Cache scope:", CACHE_SCOPE)
    print("Semantic threshold:", SEMANTIC_THRESHOLD)
    serve(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5000")))
