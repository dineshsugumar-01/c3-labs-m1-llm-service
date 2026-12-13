# C3 Labs – M1 + M2 LLM & Document RAG Service

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Vercel](https://img.shields.io/badge/Vercel-Live%20App-000000?logo=vercel&logoColor=white)](https://c3-labs-m1-llm-service.vercel.app)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![GitHub Actions](https://img.shields.io/badge/CI-Eval%20Gate-2088FF?logo=githubactions&logoColor=white)](https://github.com/dineshsugumar-01/c3-labs-m1-llm-service/actions)
[![Repository](https://img.shields.io/badge/GitHub-c3--labs--m1--llm--service-181717?logo=github)](https://github.com/dineshsugumar-01/c3-labs-m1-llm-service)

A FastAPI-based LLM inference, structured payment extraction, and Retrieval-Augmented Generation (RAG) service with automatic multi-provider failover (**Gemini → Groq → NVIDIA**), Server-Sent Events (SSE) streaming, bounded in-memory TTL/LRU caching, a per-provider circuit breaker, a Claude/ChatGPT-style static web UI, and an automated GitHub Actions evaluation CI gate.

- **Live Deployment (Vercel):** <https://c3-labs-m1-llm-service.vercel.app>
- **GitHub Repository:** <https://github.com/dineshsugumar-01/c3-labs-m1-llm-service>

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Key Features](#2-key-features)
- [3. System Architecture](#3-system-architecture)
- [4. Technology Stack](#4-technology-stack)
- [5. Project Structure](#5-project-structure)
- [6. Installation and Setup](#6-installation-and-setup)
- [7. Environment Variables](#7-environment-variables)
- [8. API Documentation](#8-api-documentation)
- [9. LLM Provider Fallback](#9-llm-provider-fallback)
- [10. Caching Architecture](#10-caching-architecture)
- [11. Model Performance and Latency Comparison](#11-model-performance-and-latency-comparison)
- [12. Testing and Verification](#12-testing-and-verification)
- [13. Docker Setup](#13-docker-setup)
- [14. Vercel & Render Deployment](#14-vercel--render-deployment)
- [15. Frontend Architecture](#15-frontend-architecture)
- [16. Limitations and Future Improvements](#16-limitations-and-future-improvements)
- [17. Lab 2 — Chat With Your Document (Milestone M2)](#17-lab-2--chat-with-your-document-milestone-m2)
- [18. Git Rollback Chain](#18-git-rollback-chain)

---

## 1. Project Overview

**C3 Labs – M1 + M2 LLM & Document RAG Service** provides a unified HTTP API and web interface over three upstream LLM providers—Google Gemini, Groq, and NVIDIA NIM—alongside an offline-ingested hybrid document search engine. It exposes:

- **`/chat`**: Conversational completion with live UTC date/time awareness, anti-sycophancy and prompt-injection guardrails, optional conversation history, custom system prompt, SSE token streaming (`stream: true`), or single JSON response (`stream: false`).
- **`/extract`**: Structured payment entity extraction from unstructured text into a strict `payments: list[PaymentItem]` + top-level compatibility schema (`name`, `amount`, `currency`, `date`), rejecting invalid calendar dates (e.g., `30 February 2026`) with `HTTP 422`.
- **`/answer`**: Grounded document QA over `docs/ai_engineering_reference.pdf` with follow-up question rewriting, hybrid BM25 + dense vector RRF search, LLM cross-reranking, a relevance gate (`RERANK_THRESHOLD=0.35`), and server-verified page citations.
- **`/health`**, **`/api/status`**, and **`/api/cache/clear`**: Operational observability and cache management endpoints.
- **`/`**: A single-page Claude/ChatGPT-style web UI served from `static/` supporting **Chat**, **Docs**, and **Extract** modes, provider routing selection, dark/light themes, and live provider/cache status monitoring.

---

## 2. Key Features

- **Automatic Multi-Provider Failover**: Routes requests across `gemini` → `groq` → `nvidia` in `auto` mode, or pins requests to a specific provider (`gemini`, `groq`, `nvidia`).
- **Pre-Stream First-Token Verification**: Awaits the first non-empty visible text token from a provider before committing SSE `meta` headers, enabling transparent failover on timeouts, `429`s, or empty streams.
- **Circuit Breaker Protection**: Tracks consecutive failures per provider and deprioritizes unhealthy providers after 2 consecutive failures for a configurable cooldown window (`60s` default).
- **SSE Streaming & Cache Replay**: Streams tokens in real time via `text/event-stream` (`meta`, `token`, `done`, `error` events) and replays cached chat responses word-by-word (`0.008s` per word).
- **Bounded TTL + LRU Cache**: Uses an `asyncio.Lock`-protected `OrderedDict` with SHA-256 normalized keys, automatic TTL expiration, LRU eviction at capacity, and automatic bypass for time-sensitive queries (`now`, `today`, `current time`, etc.).
- **Strict Structured Extraction**: Normalizes Indian commas (`₹1,50,000` → `150000`), number words (`five hundred` → `500`), relative dates, and multi-person payments, while validating calendar dates with `datetime.date`.
- **Hybrid RAG + Citation Verification**: Combines `BM25Okapi` lexical scoring with `nvidia/nemotron-3.5-embed-1b` (`2,048`-dim) cosine search via RRF (`k=60`), reranks top candidates to 5, gates low-confidence queries before answer generation, and strips any hallucinated page citations.
- **Web UI**: Vanilla HTML/CSS/JS dark/light interface with `localStorage` thread history (up to 30 non-empty threads), XSS-safe Markdown/code-block rendering, abortable streams, citation cards, and cold-start wake detection (`2200 ms`).

---

## 3. System Architecture

```mermaid
flowchart TD
    Client["Web UI (static/index.html + app.js) / HTTP Client"] -->|HTTP / SSE| FastAPI["FastAPI App (main.py)"]
    FastAPI -->|GET /| Static["StaticFiles (static/)"]
    FastAPI -->|POST /chat, /extract| Router["FallbackRouter (llm.py)"]
    FastAPI -->|POST /answer| RAG["RAG Pipeline (rag.py)"]
    FastAPI -->|GET /health, /api/status| Router
    FastAPI -->|POST /api/cache/clear| Cache["TTLCache (OrderedDict + asyncio.Lock)"]

    RAG -->|Vector + BM25 + RRF| Store["DocumentStore (chunks.json + vectors.npy)"]
    RAG -->|Rewrite / Rerank / Answer| Router
    Router <-->|Lookup / Store| Cache
    Router -->|Check Health| CB["ProviderHealth Circuit Breaker"]
    Router -->|1. Primary| Gemini["Google Gemini API (v1beta)"]
    Router -->|2. Fallback| Groq["Groq OpenAI-Compatible API"]
    Router -->|3. Final Fallback| Nvidia["NVIDIA Integrate API"]
```

---

## 4. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Web Framework** | FastAPI (`>=0.115.0`) | ASGI API server, routing, CORS middleware, `StreamingResponse` |
| **ASGI Server** | Uvicorn (`uvicorn[standard]>=0.30.0`) | HTTP/1.1 & async worker runtime |
| **HTTP Client** | HTTPX (`>=0.27.0`) | Shared `httpx.AsyncClient` for upstream streaming, embeddings, and POST calls |
| **Validation** | Pydantic (`>=2.7.0`) | Request/response schemas, input bounds, and strict `datetime.date` validation |
| **Retrieval** | NumPy (`>=1.26.0`), `rank-bm25` (`>=0.2.2`) | Cosine similarity over `vectors.npy` + `BM25Okapi` lexical search |
| **Offline Ingestion** | PyMuPDF, `pdfplumber`, `pytesseract`, `PyPDF2`, Pillow | Multi-tool PDF text, table, and scanned-page parsing (`requirements-ingest.txt`) |
| **Configuration** | `python-dotenv` (`>=1.0.1`) | Loading `.env` environment variables at startup |
| **Frontend** | HTML5, CSS3, Vanilla JS | Claude/ChatGPT-style Chat, Docs & Extract UI (`static/`) |
| **Hosting & CI** | Vercel, Docker / Render, GitHub Actions | Serverless + static edge hosting (`vercel.json`), container image, and eval CI gate |

---

## 5. Project Structure

```text
c3-labs-m1-llm-service/
├── main.py                          # FastAPI app, lifespan setup, CORS, static mount, API routes
├── llm.py                           # Schemas, TTLCache, provider adapters, FallbackRouter, embeddings
├── rag.py                           # DocumentStore (BM25 + Vector RRF), rewrite, rerank, gate, citations
├── ingest.py                        # Offline PDF parser comparison, quality checks & embedding builder
├── eval.py                          # 30-question Baseline vs Improved evaluator & CI gate (--n, --min-score)
├── test_app.py                      # Mocked pytest unit tests (6 tests) & live benchmark runner (--live)
├── golden.json                      # 30-question golden set (12 text, 6 table, 6 scan, 6 unanswerable)
├── report.md                        # Evaluation metrics, cost analysis, and failure/fix log
├── chunks.json                      # Committed 21 document chunks with section/page headers
├── vectors.npy                      # Committed 2,048-dim NVIDIA embedding matrix (21 x 2048)
├── parser_comparison.json           # Tool comparison metrics across text, table, and scanned pages
├── docs/
│   ├── ai_engineering_reference.pdf # 9-page public domain handbook (text, tables, scanned images)
│   ├── ci-green.png                 # GitHub Actions passing eval run (#49123773770)
│   └── ci-red.png                   # GitHub Actions failing eval gate drill (#49123908062)
├── static/
│   ├── index.html                   # Web UI layout (Chat, Docs, Extract) & APP_CONFIG bootstrap
│   ├── styles.css                   # Dark/light Claude-inspired theme and responsive layout
│   └── app.js                       # SSE client, localStorage threads, Markdown renderer, citation cards
├── .github/workflows/eval.yml       # Automated pytest + 10-question eval gate on every push
├── requirements.txt                 # Lightweight cloud runtime dependencies
├── requirements-ingest.txt          # Heavy offline PDF/OCR ingestion dependencies
├── vercel.json                      # Vercel static edge + Python serverless routing
├── Dockerfile                       # Python 3.11-slim container image running uvicorn
├── .dockerignore / .vercelignore    # Secret & artifact exclusions for Docker and Vercel builds
├── .env.example                     # Environment variable template
└── README.md                        # Project documentation
```

---

## 6. Installation and Setup

### Prerequisites

- Python **3.11+** (tested on Python 3.10.11 locally and 3.11 in CI/Docker)
- Valid API keys for **Gemini**, **Groq**, and **NVIDIA** (at least one provider key for `/chat`/`/extract`; `NVIDIA_API_KEY` is required for query embeddings in `/answer`)

### Windows (PowerShell)

```powershell
git clone https://github.com/dineshsugumar-01/c3-labs-m1-llm-service.git
cd c3-labs-m1-llm-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and add GEMINI_API_KEY, GROQ_API_KEY, NVIDIA_API_KEY
uvicorn main:app --reload --port 8000
```

### Linux and macOS (Bash/Zsh)

```bash
git clone https://github.com/dineshsugumar-01/c3-labs-m1-llm-service.git
cd c3-labs-m1-llm-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add GEMINI_API_KEY, GROQ_API_KEY, NVIDIA_API_KEY
uvicorn main:app --reload --port 8000
```

Once running, open `http://127.0.0.1:8000` in a browser for the web UI, or `http://127.0.0.1:8000/docs` for the FastAPI OpenAPI documentation.

---

## 7. Environment Variables

Variables are loaded from `.env` via `python-dotenv` in `main.py`, `ingest.py`, and `eval.py`, and read across `main.py`, `llm.py`, and `rag.py`.

| Variable | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `GEMINI_API_KEY` | Yes* | `""` | Google Gemini API key (`GOOGLE_API_KEY` is also accepted as a fallback) |
| `GROQ_API_KEY` | Yes* | `""` | Groq API key |
| `NVIDIA_API_KEY` | Yes* | `""` | NVIDIA NIM API key (used for LLM fallback #2 and `nemotron-3.5-embed-1b` embeddings) |
| `GEMINI_MODEL` | No | `gemini-3.5-flash-lite` | Override default Gemini model ID |
| `GROQ_MODEL` | No | `openai/gpt-oss-20b` | Override default Groq model ID |
| `NVIDIA_MODEL` | No | `nvidia/nemotron-3.5-bolt-e4b` | Override default NVIDIA chat/extract model ID |
| `NVIDIA_EMBED_MODEL` | No | `nvidia/nemotron-3.5-embed-1b` | Embedding model ID (`2,048` dimensions) used by `ingest.py` and `llm.py` |
| `GEMINI_VISION_MODEL` | No | `gemini-3.5-flash-lite` | Vision model used by `ingest.py` for scanned pages |
| `RERANK_THRESHOLD` | No | `0.35` | Minimum reranker score (`0.0..1.0`) required by `/answer` before calling the answer LLM |
| `EVAL_JUDGE_PROVIDER` | No | `groq` | Separate judge provider used by `eval.py` (`groq` judging `gemini`) |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated CORS allowed origins for external clients |
| `CACHE_TTL_SECONDS` | No | `3600` | Cache entry time-to-live in seconds (minimum clamped to `1`) |
| `CACHE_MAX_ITEMS` | No | `500` | Maximum cached entries before LRU eviction (minimum clamped to `1`) |
| `PROVIDER_TIMEOUT_SECONDS` | No | `20` | HTTPX request timeout in seconds (connect timeout is fixed at `10.0s`) |
| `CIRCUIT_BREAKER_COOLDOWN_SECONDS` | No | `60` | Cooldown duration in seconds after a provider hits 2 consecutive failures |
| `PORT` | No | `8000` | Listening port used by the Docker container `CMD` |

*\*At least one LLM key is needed for `/chat` and `/extract`; `NVIDIA_API_KEY` is needed to embed `/answer` queries against `vectors.npy`.*

---

## 8. API Documentation

### Endpoints Summary

| Method | Path | Description | Response Type |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Serves `static/index.html` (or JSON status if `static/index.html` is absent) | `text/html` / `application/json` |
| `GET` | `/health` | Returns service status, provider fallback order, and cache stats | `application/json` |
| `GET` | `/api/status` | Returns detailed per-provider configuration, circuit breaker state, and cache metrics | `application/json` |
| `POST` | `/api/cache/clear` | Clears all cached entries and resets hit/miss counters | `application/json` |
| `POST` | `/chat` | Chat completion via SSE stream (`stream: true`) or JSON (`stream: false`) | `text/event-stream` / `application/json` |
| `POST` | `/extract` | Extracts normalized payment records (`payments`, `name`, `amount`, `currency`, `date`) | `application/json` |
| `POST` | `/answer` | Grounded document RAG QA with follow-up rewrite, gating, and verified citations | `application/json` |

---

### `GET /health`

**Curl Example:**
```bash
curl -s https://c3-labs-m1-llm-service.vercel.app/health
```

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "fallback_order": ["gemini", "groq", "nvidia"],
  "cache": {
    "entries": 0,
    "max_items": 500,
    "ttl_seconds": 3600,
    "hits": 0,
    "misses": 0,
    "hit_rate_pct": 0.0
  }
}
```

---

### `GET /api/status`

**Curl Example:**
```bash
curl -s http://127.0.0.1:8000/api/status
```

**Response (`200 OK`):**
```json
{
  "order": ["gemini", "groq", "nvidia"],
  "providers": {
    "gemini": {
      "model": "gemini-3.5-flash-lite",
      "configured": true,
      "circuit_open": false,
      "consecutive_failures": 0,
      "total_requests": 4,
      "total_failures": 0,
      "last_error": null
    },
    "groq": {
      "model": "openai/gpt-oss-20b",
      "configured": true,
      "circuit_open": false,
      "consecutive_failures": 0,
      "total_requests": 0,
      "total_failures": 0,
      "last_error": null
    },
    "nvidia": {
      "model": "nvidia/nemotron-3.5-bolt-e4b",
      "configured": true,
      "circuit_open": false,
      "consecutive_failures": 0,
      "total_requests": 0,
      "total_failures": 0,
      "last_error": null
    }
  },
  "cache": {
    "entries": 1,
    "max_items": 500,
    "ttl_seconds": 3600,
    "hits": 2,
    "misses": 1,
    "hit_rate_pct": 66.7
  }
}
```

---

### `POST /api/cache/clear`

**Curl Example:**
```bash
curl -s -X POST http://127.0.0.1:8000/api/cache/clear
```

**Response (`200 OK`):**
```json
{
  "cleared": 3
}
```

---

### `POST /chat`

#### Request Schema (`ChatRequest`)

| Field | Type | Required | Default | Constraints / Notes |
| :--- | :--- | :---: | :--- | :--- |
| `message` | `string` | Yes | — | `min_length=1`, `max_length=12000` |
| `history` | `list[ChatMessage]` | No | `[]` | `max_length=30`; each item has `role` (`"user" \| "assistant" \| "system"`) and `content` (`1..12000` chars) |
| `system_prompt` | `string \| null` | No | `null` | `max_length=2000`; defaults to `build_chat_system_prompt()` (includes live UTC timestamp, anti-sycophancy, and untrusted-data translation guardrail) |
| `provider` | `string` | No | `"auto"` | `"auto" \| "gemini" \| "groq" \| "nvidia"` |
| `use_cache` | `boolean` | No | `true` | Enables/bypasses cache lookup and storage (automatically bypassed if `is_time_sensitive(message)` matches) |
| `stream` | `boolean` | No | `true` | `true` returns SSE (`text/event-stream`); `false` returns JSON (`ChatResponse`) |

#### Non-Streaming Mode (`stream: false`)

**Curl Example:**
```bash
curl -s -X POST https://c3-labs-m1-llm-service.vercel.app/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the time now?", "stream": false}'
```

**Response (`200 OK`, `ChatResponse`):**
```json
{
  "reply": "The current time is 17:52 UTC on Thursday, December 10, 2026.",
  "provider": "gemini",
  "model": "gemini-3.5-flash-lite",
  "cached": false,
  "latency_s": 0.62,
  "fallback_chain": ["gemini"]
}
```

If all attempted providers fail in non-streaming mode, the endpoint returns **`503 Service Unavailable`** with `{"detail": "All providers failed for /chat: ..."}`.

#### Streaming Mode (`stream: true`, SSE Behaviour)

**Curl Example:**
```bash
curl -N -X POST https://c3-labs-m1-llm-service.vercel.app/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Reply with just OK.", "stream": true}'
```

Response headers include `Cache-Control: no-cache`, `Connection: keep-alive`, and `X-Accel-Buffering: no`. Upstream `maxOutputTokens` / `max_tokens` is configured to `4096` so long responses finish without mid-sentence truncation. The stream emits standard SSE frames (`event: <type>\ndata: <json>\n\n`):

1. **`meta`**: Emitted once the first non-empty token arrives (or immediately on cache hit), ensuring failed providers fail over cleanly before any content is sent.
   ```text
   event: meta
   data: {"provider": "gemini", "model": "gemini-3.5-flash-lite", "cached": false, "fallback_chain": ["gemini"]}
   ```
2. **`token`**: Emitted for each upstream text chunk (or word-by-word every `0.008s` during cached replay).
   ```text
   event: token
   data: {"token": "OK"}
   ```
3. **`done`**: Emitted after completion and cache storage.
   ```text
   event: done
   data: {"provider": "gemini", "model": "gemini-3.5-flash-lite", "cached": false, "latency_s": 0.491, "fallback_chain": ["gemini"]}
   ```
4. **`error`**: Emitted if all providers fail before producing output.

---

### `POST /extract`

#### Request Schema (`ExtractRequest`)

| Field | Type | Required | Default | Constraints / Notes |
| :--- | :--- | :---: | :--- | :--- |
| `text` | `string` | Yes | — | `min_length=1`, `max_length=8000` |
| `provider` | `string` | No | `"auto"` | `"auto" \| "gemini" \| "groq" \| "nvidia"` |
| `use_cache` | `boolean` | No | `true` | Enables/bypasses cache lookup and storage |

**Curl Example (Multi-person + relative date):**
```bash
curl -s -X POST https://c3-labs-m1-llm-service.vercel.app/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Priya and Arun paid 300 rupees each yesterday."}'
```

**Response (`200 OK`, `ExtractResponse`):**
```json
{
  "name": "Priya",
  "amount": 300,
  "currency": "INR",
  "date": "2026-12-09",
  "payments": [
    { "name": "Priya", "amount": 300, "currency": "INR", "date": "2026-12-09" },
    { "name": "Arun", "amount": 300, "currency": "INR", "date": "2026-12-09" }
  ],
  "provider": "gemini",
  "model": "gemini-3.5-flash-lite",
  "cached": false,
  "latency_s": 1.998,
  "fallback_chain": ["gemini"]
}
```

- Upstream calls use `temperature: 0` and `max_tokens: 600` (`maxOutputTokens: 600`, `responseMimeType: "application/json"` on Gemini).
- `PaymentItem.date` uses Python's strict `datetime.date` type—impossible calendar dates such as `"30 February 2026"` raise `ExtractValidationError` and return **`HTTP 422 Unprocessable Entity`**.
- Returns **`503 Service Unavailable`** if all providers fail.

---

## 9. LLM Provider Fallback

### Routing Order and Provider Adapters

`FallbackRouter` in `llm.py` defines `PROVIDER_ORDER = ("gemini", "groq", "nvidia")`:

1. **Gemini** (`gemini-3.5-flash-lite`): Calls `generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse` (chat) or `:generateContent` (extract/rerank/answer) using `x-goog-api-key`. Internal thinking parts (`p.get("thought")`) are filtered out.
2. **Groq** (`openai/gpt-oss-20b`): Calls `https://api.groq.com/openai/v1/chat/completions` with Bearer auth. Automatically adds `reasoning_effort: "low"` when the model starts with `openai/gpt-oss`.
3. **NVIDIA** (`nvidia/nemotron-3.5-bolt-e4b`): Calls `https://integrate.api.nvidia.com/v1/chat/completions` with Bearer auth, and `https://integrate.api.nvidia.com/v1/embeddings` (`nvidia/nemotron-3.5-embed-1b`) for `2,048`-dim embeddings.

When `provider` is pinned (`gemini`, `groq`, or `nvidia`), only that provider is attempted. When `provider` is `"auto"`, healthy providers are ordered ahead of circuit-tripped providers (`healthy + tripped`), keeping tripped providers at the tail as a last-resort backup.

### Circuit Breaker Implementation

Each provider maintains a `ProviderHealth` state:
- **Failure threshold**: `2` consecutive failures (`threshold=2` in `ProviderHealth.record_failure`).
- **Cooldown**: Sets `cooldown_until = time.monotonic() + CIRCUIT_BREAKER_COOLDOWN_SECONDS` (default `60s`).
- **Recovery**: Any successful request resets `consecutive_failures = 0`, `cooldown_until = 0.0`, and `last_error = None`. Once `time.monotonic() >= cooldown_until`, `is_tripped()` returns `False`.

### Fallback Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Client
    participant Router as FallbackRouter
    participant Cache as TTLCache
    participant Gemini as Gemini API
    participant Groq as Groq API
    participant Nvidia as NVIDIA API

    Client->>Router: POST /chat or /extract (provider="auto")
    Router->>Cache: get(sha256_key)
    alt Cache Hit
        Cache-->>Router: Cached payload
        Router-->>Client: Response (cached=true, fallback_chain=[])
    else Cache Miss
        Cache-->>Router: None
        Router->>Gemini: Request (Primary)
        Gemini--xRouter: ProviderError (HTTP 429 / Timeout / Network)
        Note over Router: Gemini failure recorded (threshold=2 opens circuit)
        Router->>Groq: Request (Fallback 1)
        Groq--xRouter: ProviderError (HTTP 503)
        Note over Router: Groq failure recorded
        Router->>Nvidia: Request (Fallback 2)
        Nvidia-->>Router: Success response
        Note over Router: Nvidia success resets its failure count
        Router->>Cache: set(sha256_key, payload)
        Router-->>Client: Response (provider="nvidia", fallback_chain=["gemini","groq","nvidia"])
    end
```

---

## 10. Caching Architecture

Caching is implemented in `TTLCache` (`llm.py`) and instantiated once per application lifespan in `main.py`.

### Cache Key Generation

Keys are deterministic SHA-256 hashes (`<namespace>:<sha256>`) over normalized canonical JSON (`" ".join(text.split()).lower()`, `sort_keys=True`):
- **`/chat` (`chat:v2`)**: Hashes normalized `message`, `history`, `system_prompt`, and `provider`. Streaming and non-streaming calls share cached entries.
- **`/extract` (`extract:v2`)**: Hashes normalized `text`, `provider`, and `dt_date.today().isoformat()` (so relative terms like `"yesterday"` stay accurate across days).
- **`/answer` (`answer:v1`)**: Hashes normalized `rewritten_question` in `rag.py`.
- **Time-Sensitive Bypass**: Prompts matching `TIME_SENSITIVE_RE` (`now`, `today`, `yesterday`, `tomorrow`, `current time`, `current date`, `time now`, `right now`, `latest`, `live`) bypass cache lookup and storage so live-clock queries never return stale answers.

### Expiration, Eviction, and Persistence

- **Concurrency**: `get`, `set`, and `clear` acquire an `asyncio.Lock`.
- **TTL Expiration**: `_CacheEntry` tracks `expires_at = time.monotonic() + ttl_seconds` (default `3600s`), lazily evicted on `get()`.
- **LRU Eviction**: Backed by `collections.OrderedDict`; `get()` calls `move_to_end(key)` and `set()` evicts the oldest entry via `popitem(last=False)` when `len(self._store) > self.max_items` (default `500`).
- **Persistence**: In-memory only; entries reset on restart, cold serverless spin-up, or `POST /api/cache/clear`.

---

## 11. Model Performance and Latency Comparison

Live benchmark measurements recorded with `python3 test_app.py --live` against the default models:

| Provider | Default Model | Chat TTFT | Chat Total | Extract Total | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **gemini** | `gemini-3.5-flash-lite` | `1.18s` | `1.25s` | `0.62s` | OK |
| **groq** | `openai/gpt-oss-20b` | `0.66s` | `0.66s` | `0.62s` | OK |
| **nvidia** | `nvidia/nemotron-3.5-bolt-e4b` | `0.37s` | `0.54s` | `0.78s` | OK |

*Notes: Chat TTFT and Total are averaged over two benchmark prompts in `_bench_providers()`; Extract Total times `"Rahul paid 500 rupees on 3 Dec"`.*

---

## 12. Testing and Verification

`test_app.py` supports both offline unit tests and live provider verification:

### 1. Mocked Unit Tests (`pytest`)

Uses `monkeypatch` to simulate provider failures, invalid dates, cache hits, and RAG retrieval without spending API quota (**6/6 passing**):

- `test_extract_fallback_and_cache`: Verifies Gemini `429` failover to Groq and normalized whitespace/casing cache hit (`0` extra provider calls).
- `test_extract_rejects_impossible_date_and_bypasses_time_cache`: Verifies `HTTP 422` on impossible dates and verifies `"What is the time now?"` bypasses the cache.
- `test_chat_stream_fallback_and_cache`: Verifies SSE failover (`gemini` → `groq` → `nvidia`) and cached SSE word-by-word replay.
- `test_circuit_breaker_prioritizes_healthy_provider`: Verifies 2 consecutive Gemini failures open `circuit_open: true` in `/api/status` and route the next request straight to Groq.
- `test_ui_and_health_routes`: Verifies `/`, `/static/styles.css`, `/static/app.js`, `/health`, and presence of Chat, Docs, and Extract controls.
- `test_answer_citations_rewrite_and_gate`: Verifies follow-up rewriting with history, dropping hallucinated `[p.99]` citations, and skipping the answer generator when gated (`found: false`).

```bash
pytest -v test_app.py
```

### 2. Live Provider Benchmark & Sample Suite (`--live`)

```bash
python3 test_app.py --live
```

---

## 13. Docker Setup

`Dockerfile` uses `python:3.11-slim`, installs `requirements.txt`, copies `main.py`, `llm.py`, `rag.py`, `chunks.json`, `vectors.npy`, and `static/`, and launches `uvicorn` on `${PORT:-8000}`:

```bash
# Build the image
docker build -t c3-labs-m1-llm-service .

# Run the container with your .env file
docker run --rm -p 8000:8000 --env-file .env c3-labs-m1-llm-service
```

`.dockerignore` excludes `.env`, `.env.local`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.git/`, and `.DS_Store`.

---

## 14. Vercel & Render Deployment

### Vercel (Primary Live Deployment)

`vercel.json` routes `/static/*` and `/` directly to `@vercel/static` on Vercel's edge CDN and routes `/chat`, `/extract`, `/answer`, `/health`, `/api/status`, and `/api/cache/clear` to `main.py` (`@vercel/python`).

```bash
vercel link --yes --project c3-labs-m1-llm-service
vercel env add GEMINI_API_KEY production
vercel env add GROQ_API_KEY production
vercel env add NVIDIA_API_KEY production
vercel deploy --prod --yes
```

### Render (Alternative Web Service)

1. Connect the GitHub repo as a **Python Web Service**:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
2. Add `GEMINI_API_KEY`, `GROQ_API_KEY`, and `NVIDIA_API_KEY` under **Environment**.
3. `static/app.js` displays `#wakeBanner` (`"Waking up the server, please wait..."`) automatically if a request takes more than `2200 ms` to start responding.

---

## 15. Frontend Architecture

Bundled in `static/` and served alongside the FastAPI backend:

- **FastAPI Static Serving (`main.py`)**: Mounts `static/` at `/static` via `StaticFiles` and serves `static/index.html` at `GET /`.
- **UI Capabilities (`static/index.html`, `static/styles.css`, `static/app.js`)**:
  - **Three Composer Modes**: **Chat** (`/chat` SSE streaming), **Docs** (`/answer` grounded document QA with citation cards), and **Extract** (`/extract` structured payment cards + JSON copy).
  - **Thread History**: Persists up to 30 non-empty conversations (`c3_llm_threads_v2`) in `localStorage` without spawning empty duplicate threads on `+ New chat`.
  - **Controls**: Provider routing selector (`auto`, `gemini`, `groq`, `nvidia`), `use_cache` toggle, dark/light theme switcher, stream abort (`Stop`), live provider health dots (`/api/status`), and cache clear (`POST /api/cache/clear`).
  - **XSS-Safe Markdown**: HTML-escapes model output before formatting headings, lists, inline code, and fenced code blocks with Copy buttons.

---

## 16. Limitations and Future Improvements

- **In-Memory Cache & Circuit State**: `TTLCache` and `ProviderHealth` live in per-process memory and reset across serverless cold starts or restarts; migrating to Redis (e.g., Upstash) would share state across instances.
- **Fixed Extraction Schema**: `/extract` targets payment records (`name`, `amount`, `currency`, `date`); dynamic caller-supplied schemas could generalize it further.
- **No Request Auth / Rate Limiting**: Public endpoints including `/api/cache/clear` rely on upstream provider keys remaining server-side; adding bearer token auth and per-IP rate limiting is recommended before opening to wider traffic.
- **Static Committed Index**: `chunks.json` and `vectors.npy` hold the pre-ingested index for `docs/ai_engineering_reference.pdf`; scaling to large multi-user corpora would require pgvector (with `halfvec` for `2,048`-dim NVIDIA vectors) and a `/ingest` upload worker.

---

## 17. Lab 2 — Chat With Your Document (Milestone M2)

### A. Project Overview

Lab 2 adds grounded **Retrieval-Augmented Generation (RAG)** via `POST /answer`. A 9-page reference PDF ([docs/ai_engineering_reference.pdf](docs/ai_engineering_reference.pdf)) containing normal prose, multi-column tables, and rasterized scanned image pages is parsed offline on the developer's laptop by `ingest.py`, quality-checked, chunked, and embedded into `chunks.json` and `vectors.npy`. At runtime, `POST /answer` rewrites follow-up questions using conversation history, runs hybrid BM25 + dense vector search merged via Reciprocal Rank Fusion (RRF), reranks the top candidates down to 5, applies a relevance gate (`RERANK_THRESHOLD=0.35`), and generates grounded answers with server-verified page citations through the Lab 1 `FallbackRouter` and `TTLCache`.

### B. Pipeline Diagram

```mermaid
flowchart LR
    subgraph Laptop ["Offline Ingestion (ingest.py)"]
        PDF["docs/ai_engineering_reference.pdf<br/>(Text, Tables, Scans)"] --> Parse["Page Router<br/>(PyMuPDF / pdfplumber / Gemini Vision)"]
        Parse --> QC["Quality Check<br/>(Flag numeric/short titles)"]
        QC --> Chunk["Chunk (120w + 30w overlap)<br/>Intact tables + headers"]
        Chunk --> Embed["NVIDIA nemotron-3.5-embed-1b<br/>(2,048 dims)"]
        Embed --> Store["Commit chunks.json + vectors.npy"]
    end

    subgraph Cloud ["Online Runtime (main.py + rag.py)"]
        Store --> Search["BM25 + Cosine Vector Search"]
        Q["POST /answer<br/>Question + History"] --> Rewrite["Follow-up Rewrite"]
        Rewrite --> Search
        Search --> RRF["RRF (k=60, Top 20)"]
        RRF --> Rerank["Cross-Rerank -> Top 5"]
        Rerank --> Gate{"Best Score >= 0.35?"}
        Gate -- "Pass" --> Router["Lab 1 FallbackRouter"]
        Router --> Answer["Grounded Answer + Verified [p.N] Citations"]
        Gate -- "Fail" --> IDK["I don't know (found=false, citations=[])"]
    end
```

### C. Parser Comparison (`parser_comparison.json`)

| Page Type | Tool | What Came Out | What Was Wrong | Selected Tool |
| :--- | :--- | :--- | :--- | :--- |
| **Normal text (p.1)** | `PyMuPDF (fitz)` | 211 words; clean headings & paragraphs | None (best speed and whitespace handling) | **PyMuPDF** |
| **Normal text (p.1)** | `PyPDF2` | 211 words extracted | Occasional tight spacing/line breaks around punctuation | — |
| **Table page (p.6)** | `PyMuPDF` (plain text) | 151 words flattened line-by-line | Loses column/row alignment; splits cells across separate lines | — |
| **Table page (p.6)** | `pdfplumber` | 2 structured tables (13 rows) with exact cell boundaries | Slightly slower than PyMuPDF; requires pairing with prose extraction | **pdfplumber** |
| **Scanned image (p.8)** | `PyMuPDF` | 0 words (0 chars) | Cannot read rasterized/scanned images without OCR | — |
| **Scanned image (p.8)** | `Tesseract OCR` | 117 words (`C3 Labs Scanned Notice: Milestone M2 Policy a 5...`) | Sensitive to tilt/font artifacts and drops clean structure | Fallback OCR |
| **Scanned image (p.8)** | `Gemini Vision` | 116 words; clean reading order & headings | Requires API call/network and manual spot-checking for hallucinations | **Gemini Vision** |

> **Quality check (`ingest.py`):** Chunk `c_17` (Page 8) had heading `'5'` (only a number / `< 3` letters) and was automatically flagged `"needs a person to check"` while remaining visible in `chunks.json`.

### D. `POST /answer` API Documentation

- **Request Schema (`AnswerRequest`)**:
  ```json
  {
    "question": "What about its credits?",
    "history": [
      { "role": "user", "content": "What is 24BSMA201?" },
      { "role": "assistant", "content": "Discrete Structures [p.6]." }
    ]
  }
  ```
- **Response Schema (`AnswerResponse`, `found: true`)**:
  ```json
  {
    "answer": "Course 24BSMA201 is worth 4 credits [p.6].",
    "found": true,
    "citations": [
      {
        "source": "ai_engineering_reference.pdf",
        "page": 6,
        "quote": "| Course Code | Course Title | Category | Semester | Credits |\n| --- | --- | --- | --- | --- |\n| 24BSMA201 | Discrete Structures | Basic Science (BS) | Sem 2 | 4 |"
      }
    ]
  }
  ```
- **Unanswerable Behaviour (`found: false`)**: When the best reranker score is below `RERANK_THRESHOLD` (`0.35`), the answer LLM is **not** called and `/answer` returns:
  ```json
  {
    "answer": "I don't know. I could not find this in the document.",
    "found": false,
    "citations": []
  }
  ```
- **Citation Verification**: Citations are constructed deterministically from the 5 sent chunks; any page number cited by the model that is not in those 5 chunks is discarded.

### E. Setup, Ingestion & Evaluation Instructions

```bash
# 1. Install runtime dependencies (Vercel / Render + local)
pip install -r requirements.txt

# 2. Install offline ingestion dependencies (PyMuPDF, pdfplumber, pytesseract, PyPDF2, Pillow)
pip install -r requirements-ingest.txt

# 3. Parse, quality-check, and embed docs/ai_engineering_reference.pdf into chunks.json + vectors.npy
python3 ingest.py

# 4. Run automated unit tests (6/6 passing)
pytest -v test_app.py

# 5. Run full 30-question Baseline vs Improved eval -> report.md
python3 eval.py

# 6. Run 10-question CI eval gate (exits 1 if score < 0.70)
python3 eval.py --n 10 --min-score 0.70
```

### F. Evaluation Results (`report.md`, `golden.json` — 30 Questions)

Measured using Gemini `gemini-3.5-flash-lite` as generator and Groq `openai/gpt-oss-20b` as a separate judge model receiving identical material for both runs. Paid reference pricing (`$0.10 / 1M` input, `$0.40 / 1M` output for Gemini; `$0.02 / 1M` input for NVIDIA embeddings) is documented in [report.md](report.md).

| Number in `report.md` | Baseline (Vector-only) | Improved (Hybrid + RRF + Rerank + Gate + Rewrite) |
| :--- | :---: | :---: |
| Right page in the top 5 (of 24 answerable) | `24 / 24` | `24 / 24` |
| Right page cited in the answer (of 24) | `24 / 24` | `23 / 24` |
| Answer correct (judge or exact match, of 30) | `27 / 30 (90%)` | **`28 / 30 (93%)`** |
| Correct `"I don't know"` on unanswerable questions (of 6) | `6 / 6` | `6 / 6` |
| Wrong `"I don't know"` on answerable questions (of 24) | `0 / 24` | `0 / 24` |
| Median seconds and p95 seconds | `1.31s / 1.78s` | `2.19s / 2.81s` |
| Tokens and cost per question | `1033.9 in + 40.8 out ($0.000120)` | `2372.6 in + 130.4 out ($0.000290)` |

### G. CI Eval Gate (`.github/workflows/eval.yml`)

Runs `pytest -q` and `python eval.py --n 10 --min-score 0.70` on every `push` using repository secrets `NVIDIA_API_KEY`, `GEMINI_API_KEY`, and `GROQ_API_KEY`.

- **Green Run (`Success` — Run `#49123773770`):**
  ![Green CI Run](docs/ci-green.png)
- **Red Run (`Failure` — Intentionally Broken Prompt, Run `#49123908062`):**
  ![Red CI Run](docs/ci-red.png)

---

## 18. Git Rollback Chain

Every milestone step is tagged and merged into `main` using `--no-ff` so you can roll back to M1 or any intermediate M2 checkpoint cleanly:

| Tag | Checkpoint | Rollback Command |
| :--- | :--- | :--- |
| `v1.0-m1-stable` | Milestone M1 LLM service & UI prior to M2 | `git checkout v1.0-m1-stable` |
| `m2.1-ingest` | Domain PDF, `ingest.py`, `chunks.json`, `vectors.npy` | `git checkout m2.1-ingest` |
| `m2.2-answer` | `/answer` hybrid RAG, reranker, gate, citations & Docs UI | `git checkout m2.2-answer` |
| `m2.3-eval` | `golden.json` (30 questions), `eval.py`, `report.md` | `git checkout m2.3-eval` |
| `m2.4-ci` | `.github/workflows/eval.yml` + reverted CI failure drill | `git checkout m2.4-ci` |
| `v2.0-m2-stable` | Final M2 `--no-ff` merge on `main` | `git revert -m 1 v2.0-m2-stable` |
