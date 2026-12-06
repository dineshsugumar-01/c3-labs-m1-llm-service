# C3 Labs M1 — Resilient LLM Service & Chat UI

A lightweight FastAPI LLM backend with a Claude/ChatGPT-style **Chat & Extract** web UI, automatic multi-provider failover (**Gemini → Groq → NVIDIA**), word-by-word streaming (`/chat`), structured JSON extraction (`/extract`), bounded TTL caching, and Docker / Render / Vercel deployment support.

## Links

- **Live Vercel App (UI + API):** <https://c3-labs-m1-llm-service.vercel.app>
- **GitHub Repository:** <https://github.com/dineshsugumar-01/c3-labs-m1-llm-service>

## Project Structure

```text
├── main.py          # FastAPI server (/chat, /extract, /health, static UI)
├── llm.py           # Schemas, TTL cache, Gemini/Groq/NVIDIA adapters, fallback router
├── test_app.py      # Unit tests + live sample & benchmark runner (--live)
├── static/          # Claude/ChatGPT-style Chat & Extract UI (index.html, styles.css, app.js)
├── vercel.json      # Vercel Python + static edge routing config
├── Dockerfile       # Container build for uvicorn on $PORT
├── requirements.txt
└── .env.example
```

---

## Model Latency Benchmark

Measured live with `python3 test_app.py --live`:

| Provider | Model | Chat TTFT | Chat Total | Extract Total | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| gemini | `gemini-3.5-flash-lite` | 1.18s | 1.25s | 0.62s | OK |
| groq | `openai/gpt-oss-20b` | 0.66s | 0.66s | 0.62s | OK |
| nvidia | `nvidia/nemotron-3.5-bolt-e4b` | 0.37s | 0.54s | 0.78s | OK |

---

## Tested Samples (Observed Output)

### 1. `/chat` — Cache Miss vs Cache Hit (`stream: false`)
- **Input:** `{"message": "Give a 1-line summary of what FastAPI is.", "stream": false}`
- **First call (miss, `0.62s`):**
  ```json
  {
    "reply": "FastAPI is a modern, high-performance Python web framework for building APIs quickly, based on standard Python type hints.",
    "provider": "gemini",
    "model": "gemini-3.5-flash-lite",
    "cached": false,
    "latency_s": 0.62,
    "fallback_chain": ["gemini"]
  }
  ```
- **Repeat call (hit, `0.0s`, 0 quota):**
  ```json
  {
    "reply": "FastAPI is a modern, high-performance Python web framework for building APIs quickly, based on standard Python type hints.",
    "provider": "gemini",
    "model": "gemini-3.5-flash-lite",
    "cached": true,
    "latency_s": 0.0,
    "fallback_chain": []
  }
  ```

### 2. `/chat` — Streaming SSE (`stream: true`)
- **Input:** `{"message": "Count 1 to 5 separated by commas."}`
- **Observed SSE events:**
  ```text
  event: meta  | data: {"provider": "gemini", "model": "gemini-3.5-flash-lite", "cached": false, "fallback_chain": ["gemini"]}
  event: token | data: {"token": "1,"}
  event: token | data: {"token": " 2, 3, 4, 5"}
  event: done  | data: {"provider": "gemini", "model": "gemini-3.5-flash-lite", "cached": false, ...}
  ```

### 3. `/extract` — Messy Text to Clean JSON
- **Sample A (`0.592s` miss → `0.0s` cache hit):**
  - Input: `{"text": "Rahul paid 500 rupees on 3 Dec"}`
  - Output: `{"name": "Rahul", "amount": "500 rupees", "date": "3 Dec", "provider": "gemini", "cached": false}`
  - Repeat output: `{"name": "Rahul", "amount": "500 rupees", "date": "3 Dec", "provider": "gemini", "cached": true, "latency_s": 0.0}`
- **Sample B (`0.611s`):**
  - Input: `{"text": "Invoice settled by Priya Sharma for $1,250.00 on 2026-11-18 via UPI"}`
  - Output: `{"name": "Priya Sharma", "amount": "$1,250.00", "date": "2026-11-18", "provider": "gemini", "cached": false}`

- **Sample C (`https://c3-labs-m1-llm-service.vercel.app/extract` live on Vercel, `0.547s`):**
  - Input: `{"text": "Rahul paid 500 rupees on 3 Dec"}`
  - Output: `{"name": "Rahul", "amount": "500 rupees", "date": "3 Dec", "provider": "gemini", "cached": false, "latency_s": 0.547}`

---

## Run Locally & Test

```bash
pip install -r requirements.txt
cp .env.example .env   # Add GEMINI_API_KEY, GROQ_API_KEY, NVIDIA_API_KEY
uvicorn main:app --reload --port 8000
```

- Open **http://127.0.0.1:8000** for the Chat UI
- Unit tests (mocked providers + UI/health checks): `pytest -v test_app.py`
- Live benchmark + sample suite: `python3 test_app.py --live`

---

## Docker & Render Deployment

### Docker
```bash
docker build -t llm-service .
docker run --rm -p 8000:8000 --env-file .env llm-service
```

### Render (Free Web Service)
- **Runtime:** Python
- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Environment:** Set `GEMINI_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY` (and `ALLOWED_ORIGINS` if connecting an external frontend).
