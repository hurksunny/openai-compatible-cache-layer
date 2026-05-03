const http = require('http');
const { Readable } = require('stream');

const PORT = Number(process.env.PORT || 3200);
const NEW_API_BASE_URL = process.env.NEW_API_BASE_URL || 'http://127.0.0.1:3000';
const CACHE_API_BASE_URL = process.env.CACHE_API_BASE_URL || 'http://127.0.0.1:5000';

const MAX_BODY_BYTES = Number(process.env.MAX_BODY_BYTES || 1024 * 1024 * 50);
const UPSTREAM_TIMEOUT_MS = Number(process.env.UPSTREAM_TIMEOUT_MS || 600000);

function nowIso() {
  return new Date().toISOString();
}

function sendJson(res, statusCode, data, extraHeaders = {}) {
  const body = JSON.stringify(data);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Authorization, Content-Type, Accept, X-Use-GPTCache, X-Skip-GPTCache',
    ...extraHeaders,
  });
  res.end(body);
}

function sendText(res, statusCode, text, extraHeaders = {}) {
  res.writeHead(statusCode, {
    'Content-Type': 'text/plain; charset=utf-8',
    'Cache-Control': 'no-store',
    'Access-Control-Allow-Origin': '*',
    ...extraHeaders,
  });
  res.end(text);
}

function handleOptions(res) {
  res.writeHead(204, {
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Authorization, Content-Type, Accept, X-Use-GPTCache, X-Skip-GPTCache',
    'Access-Control-Max-Age': '86400',
  });
  res.end();
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];

    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        reject(new Error('请求体过大'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });

    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function parseJsonBuffer(buffer) {
  const text = buffer.toString('utf8').replace(/^\uFEFF/, '');
  return JSON.parse(text);
}

function hasOwn(obj, key) {
  return Object.prototype.hasOwnProperty.call(obj || {}, key);
}

function isPlainTextMessage(message) {
  return !!message && typeof message === 'object' && typeof message.content === 'string';
}

function isSafeRoleForAutoCache(role) {
  // 自动缓存只允许普通用户/助手轮次，避免把 system/developer/tool 场景送入语义缓存导致错配。
  return role === 'user' || role === 'assistant';
}

function isCacheSafe(body, { explicit = false } = {}) {
  if (!body || typeof body !== 'object') return false;

  // 流式、工具、多模态、结构化输出全部不缓存，直接走 New API。
  if (body.stream === true) return false;
  if (hasOwn(body, 'tools')) return false;
  if (hasOwn(body, 'tool_choice')) return false;
  if (hasOwn(body, 'functions')) return false;
  if (hasOwn(body, 'function_call')) return false;
  if (hasOwn(body, 'response_format')) return false;
  if (hasOwn(body, 'modalities')) return false;
  if (hasOwn(body, 'audio')) return false;
  if (hasOwn(body, 'input')) return false;

  if (!Array.isArray(body.messages) || body.messages.length === 0) return false;
  if (!body.messages.every(isPlainTextMessage)) return false;

  // 默认自动缓存更保守：不缓存 system/developer/tool 等 agent/runtime 上下文。
  // 如果客户端显式加 X-Use-GPTCache:true，则允许 system 纯文本，但仍不允许 tool/多模态。
  if (!explicit && !body.messages.every((m) => isSafeRoleForAutoCache(m.role))) return false;
  if (explicit && body.messages.some((m) => m.role === 'tool')) return false;

  const text = JSON.stringify(body.messages).toLowerCase();
  if (text.includes('image_url') || text.includes('input_image') || text.includes('data:image/')) {
    return false;
  }

  return true;
}

function shouldUseCache(req, body) {
  const skip = String(req.headers['x-skip-gptcache'] || '').toLowerCase();
  if (skip === 'true' || skip === '1' || skip === 'yes') return false;

  const explicitRaw = String(req.headers['x-use-gptcache'] || '').toLowerCase();
  const explicit = explicitRaw === 'true' || explicitRaw === '1' || explicitRaw === 'yes';

  if (explicit) return isCacheSafe(body, { explicit: true });

  // 默认自动缓存。若要最保守：启动前设置 DEFAULT_CACHE=false。
  const defaultCache = String(process.env.DEFAULT_CACHE || 'true').toLowerCase() !== 'false';
  return defaultCache && isCacheSafe(body, { explicit: false });
}

function copyRequestHeaders(req) {
  const headers = {};

  for (const [key, value] of Object.entries(req.headers)) {
    const lower = key.toLowerCase();
    if (
      lower === 'host' ||
      lower === 'content-length' ||
      lower === 'connection' ||
      lower === 'accept-encoding' ||
      lower === 'x-use-gptcache' ||
      lower === 'x-skip-gptcache'
    ) {
      continue;
    }
    headers[key] = value;
  }

  headers['content-type'] = headers['content-type'] || 'application/json';
  return headers;
}

function isValidChatCompletion(data) {
  const choice = data && Array.isArray(data.choices) && data.choices[0];
  const message = choice && choice.message;
  return !!(message && (typeof message.content === 'string' || Array.isArray(message.tool_calls)));
}

async function forwardJson(req, rawBody, baseUrl, path, { validateChat = false } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), UPSTREAM_TIMEOUT_MS);

  try {
    const response = await fetch(`${baseUrl}${path}`, {
      method: 'POST',
      headers: copyRequestHeaders(req),
      body: rawBody,
      signal: controller.signal,
    });

    const text = await response.text();
    let data = null;

    try {
      data = text ? JSON.parse(text) : {};
    } catch (error) {
      const err = new Error(`上游返回非 JSON，HTTP ${response.status}，前 300 字：${text.slice(0, 300)}`);
      err.status = response.status;
      err.rawText = text;
      throw err;
    }

    if (!response.ok) {
      const message = data?.error?.message || data?.message || data?.error || `上游请求失败：HTTP ${response.status}`;
      const err = new Error(message);
      err.status = response.status;
      err.data = data;
      throw err;
    }

    if (validateChat && !isValidChatCompletion(data)) {
      const err = new Error('缓存上游返回的不是有效 chat.completion 结构');
      err.status = 502;
      err.data = data;
      throw err;
    }

    return { status: response.status, data, headers: response.headers };
  } finally {
    clearTimeout(timer);
  }
}

async function forwardRawStream(req, res, rawBody, baseUrl, path, extraHeaders = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), UPSTREAM_TIMEOUT_MS);

  try {
    const response = await fetch(`${baseUrl}${path}`, {
      method: 'POST',
      headers: copyRequestHeaders(req),
      body: rawBody,
      signal: controller.signal,
    });

    const headers = {
      'Access-Control-Allow-Origin': '*',
      'Cache-Control': 'no-store',
      'X-Cache-Proxy': 'bypass-stream',
      'X-Cache-Proxy-Upstream': 'new-api',
      ...extraHeaders,
    };

    const contentType = response.headers.get('content-type');
    if (contentType) headers['Content-Type'] = contentType;

    res.writeHead(response.status, headers);

    if (!response.body) {
      res.end();
      return;
    }

    Readable.fromWeb(response.body).pipe(res);
  } catch (error) {
    if (!res.headersSent) {
      sendJson(res, error.status || 502, {
        error: {
          message: error?.message || String(error),
          type: 'new_api_stream_error',
        },
      }, {
        'X-Cache-Proxy': 'bypass-stream-error',
        'X-Cache-Proxy-Upstream': 'new-api',
      });
    } else {
      res.destroy(error);
    }
  } finally {
    clearTimeout(timer);
  }
}

async function handleChatCompletions(req, res) {
  let rawBody;
  let body;

  try {
    rawBody = await readBody(req);
    body = parseJsonBuffer(rawBody);
  } catch (error) {
    return sendJson(res, 400, {
      error: {
        message: error?.message || '请求体不是合法 JSON',
        type: 'invalid_request_error',
      },
    });
  }

  const path = '/v1/chat/completions';

  // 重要：stream=true 必须原样转发 SSE，不能读成 JSON。
  if (body.stream === true) {
    return forwardRawStream(req, res, rawBody, NEW_API_BASE_URL, path);
  }

  const cacheWanted = shouldUseCache(req, body);

  if (!cacheWanted) {
    try {
      const result = await forwardJson(req, rawBody, NEW_API_BASE_URL, path);
      return sendJson(res, result.status, result.data, {
        'X-Cache-Proxy': 'bypass',
        'X-Cache-Proxy-Upstream': 'new-api',
      });
    } catch (error) {
      return sendJson(res, error.status || 502, error.data || {
        error: {
          message: error?.message || String(error),
          type: 'new_api_error',
        },
      }, {
        'X-Cache-Proxy': 'bypass-error',
        'X-Cache-Proxy-Upstream': 'new-api',
      });
    }
  }

  // 生产关键：缓存服务失败不能影响主接口。GPTCache 失败时自动回源 New API。
  try {
    const result = await forwardJson(req, rawBody, CACHE_API_BASE_URL, path, { validateChat: true });
    return sendJson(res, result.status, result.data, {
      'X-Cache-Proxy': 'cache',
      'X-Cache-Proxy-Upstream': 'gptcache',
    });
  } catch (cacheError) {
    console.warn(`[${nowIso()}] GPTCache failed, fallback to New API: ${cacheError?.message || cacheError}`);

    try {
      const result = await forwardJson(req, rawBody, NEW_API_BASE_URL, path);
      return sendJson(res, result.status, result.data, {
        'X-Cache-Proxy': 'fallback',
        'X-Cache-Proxy-Upstream': 'new-api',
        'X-GPTCache-Error': String(cacheError?.message || cacheError).slice(0, 200),
      });
    } catch (newApiError) {
      return sendJson(res, newApiError.status || 502, newApiError.data || {
        error: {
          message: newApiError?.message || String(newApiError),
          type: 'new_api_error',
        },
      }, {
        'X-Cache-Proxy': 'fallback-error',
        'X-Cache-Proxy-Upstream': 'new-api',
        'X-GPTCache-Error': String(cacheError?.message || cacheError).slice(0, 200),
      });
    }
  }
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);

    if (req.method === 'OPTIONS') return handleOptions(res);

    if (req.method === 'GET' && (url.pathname === '/' || url.pathname === '/health')) {
      return sendText(res, 200, 'chat cache proxy ok');
    }

    if (req.method === 'POST' && (url.pathname === '/v1/chat/completions' || url.pathname === '/v1/chat/completions/')) {
      return handleChatCompletions(req, res);
    }

    return sendJson(res, 404, {
      error: {
        message: `Not found: ${req.method} ${url.pathname}`,
        type: 'not_found',
      },
    });
  } catch (error) {
    return sendJson(res, 500, {
      error: {
        message: error?.message || String(error),
        type: 'internal_error',
      },
    });
  }
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`[${nowIso()}] chat cache proxy listening on http://127.0.0.1:${PORT}`);
  console.log(`[${nowIso()}] new api: ${NEW_API_BASE_URL}`);
  console.log(`[${nowIso()}] gptcache: ${CACHE_API_BASE_URL}`);
  console.log(`[${nowIso()}] default cache: ${String(process.env.DEFAULT_CACHE || 'true')}`);
});
