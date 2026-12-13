# C3 Labs M1 + M2 — Resilient LLM Gateway & Document RAG Service

A lightweight FastAPI LLM + RAG backend with a Claude/ChatGPT-style **Chat, Docs (RAG), and Extract** web UI, automatic multi-provider failover (**Gemini → Groq → NVIDIA**), word-by-word streaming (`/chat`), structured JSON extraction (`/extract`), grounded document QA with citations & `"I don't know"` gating (`/answer`), bounded TTL caching, and a GitHub Actions eval CI gate.

## Links

- **Live Vercel App (UI + API):** <https://c3-labs-m1-llm-service.vercel.app>
- **GitHub Repository:** <https://github.com/dineshsugumar-01/c3-labs-m1-llm-service>

---

## M2 RAG Pipeline Architecture

```mermaid
flowchart LR
    subgraph Laptop ["Offline Ingestion (ingest.py)"]
        A["PDF Pages<br/>(Text / Table / Scan)"] --> B["Page Router<br/>PyMuPDF / pdfplumber / Gemini Vision"]
        B --> C["Chunk + Quality Check<br/>120w + 30w overlap / intact tables"]
        C --> D["NVIDIA Embed (2,048d)<br/>chunks.json + vectors.npy"]
    end

    subgraph Server ["Online Runtime (main.py + rag.py)"]
        E["POST /answer<br/>Question + History"] --> F["Follow-up Rewrite<br/>(if history non-empty)"]
        F --> G["Hybrid Search + RRF<br/>BM25 + Cosine -> Top 20"]
        G --> H["Cross-Reranker<br/>Top 20 -> Top 5"]
        H --> I{"Best Score >= 0.35?"}
        I -- "No" --> J["Gate: found=false<br/>I don't know (0 LLM gen)"]
        I -- "Yes" --> K["Fallback Router<br/>Gemini -> Groq -> NVIDIA"]
        K --> L["Verified Citations [p.N]<br/>+ TTL Cache"]
    end

    D --> G
```

---

## Parser Comparison (`docs/ai_engineering_reference.pdf`)

| Page Type | Tool | What Came Out | What Was Wrong |
| :--- | :--- | :--- | :--- |
| Normal text (p.1) | **PyMuPDF (`fitz`)** | 211 words; clean headings & paragraphs | None (best speed and whitespace handling) |
| Normal text (p.1) | PyPDF2 | 211 words extracted | Occasional tight spacing/line breaks around punctuation |
| Table page (p.6) | **pdfplumber** | Extracted 2 structured tables (13 rows) with exact cell boundaries | Slightly slower than PyMuPDF; requires pairing with prose extraction |
| Table page (p.6) | PyMuPDF (plain text) | 151 words flattened line-by-line | Loses column/row alignment; splits cells across separate lines |
| Scanned image (p.8) | PyMuPDF | 0 words (0 chars) | Cannot read rasterized/scanned images without OCR |
| Scanned image (p.8) | Tesseract OCR | 117 words (`C3 Labs Scanned Notice: Milestone M2 Policy a 5...`) | Sensitive to tilt/font artifacts and drops clean structure |
| Scanned image (p.8) | **Gemini Vision** | 116 words; clean reading order & headings | Requires API call/network and manual spot-checking for hallucinations |

> **Quality check (`ingest.py`):** Chunk `c_17` (p.8) had heading `'5'` (only a number / `< 3` letters) and was automatically flagged `"needs a person to check"` without hiding it.

---

## Baseline vs Improved Evaluation (`golden.json` — 30 Questions)

Full breakdown and failure analysis live in [report.md](report.md).

| Number in `report.md` | Baseline | Improved |
| :--- | :---: | :---: |
| Right page in the top 5 (of 24 answerable) | 24 / 24 | 24 / 24 |
| Right page cited in the answer (of 24) | 24 / 24 | 23 / 24 |
| Answer correct (judge or exact match, of 30) | 27 / 30 (90%) | **28 / 30 (93%)** |
| Correct `"I don't know"` on unanswerable questions (of 6) | 6 / 6 | 6 / 6 |
| Wrong `"I don't know"` on answerable questions (of 24) | 0 / 24 | 0 / 24 |
| Median seconds and p95 seconds | 1.31s / 1.78s | 2.19s / 2.81s |
| Tokens and cost per question | 1033.9 in + 40.8 out (\$0.000120) | 2372.6 in + 130.4 out (\$0.000290) |

---

## GitHub Actions CI Eval Gate

Runs `pytest -q` and `python eval.py --n 10 --min-score 0.70` on every push (`.github/workflows/eval.yml`).

### Green Run (`Success` — Run `#49123773770`)
![Green CI Run](docs/ci-green.png)

### Red Run (`Failure` — Intentionally Broken Prompt, Run `#49123908062`)
![Red CI Run](docs/ci-red.png)

---

## Git Rollback Chain

Every milestone stage is tagged and merged cleanly with `--no-ff` so you can inspect or roll back to any checkpoint:

| Tag | Checkpoint | Rollback Command |
| :--- | :--- | :--- |
| `v1.0-m1-stable` | M1 LLM service & UI before M2 | `git checkout v1.0-m1-stable` |
| `m2.1-ingest` | Domain PDF, `ingest.py`, `chunks.json`, `vectors.npy` | `git checkout m2.1-ingest` |
| `m2.2-answer` | `/answer` hybrid RAG, reranker, gate, citations & Docs UI | `git checkout m2.2-answer` |
| `m2.3-eval` | `golden.json` (30 questions), `eval.py`, `report.md` | `git checkout m2.3-eval` |
| `m2.4-ci` | `.github/workflows/eval.yml` + reverted CI failure drill | `git checkout m2.4-ci` |
| `v2.0-m2-stable` | Final M2 merge into `main` | `git revert -m 1 HEAD` (reverts entire M2 merge cleanly) |

---

## M1 Model Latency Benchmark & Samples

| Provider | Model | Chat TTFT | Chat Total | Extract Total | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| gemini | `gemini-3.5-flash-lite` | 1.18s | 1.25s | 0.62s | OK |
| groq | `openai/gpt-oss-20b` | 0.66s | 0.66s | 0.62s | OK |
| nvidia | `nvidia/nemotron-3.5-bolt-e4b` | 0.37s | 0.54s | 0.78s | OK |

### `/answer` Sample
```bash
curl -X POST https://c3-labs-m1-llm-service.vercel.app/answer \
  -H "Content-Type: application/json" \
  -d '{"question": "What about its credits?", "history": [{"role": "user", "content": "What is 24BSMA201?"}, {"role": "assistant", "content": "Discrete Structures [p.6]."}]}'
```

### `/extract` Sample
```bash
curl -X POST https://c3-labs-m1-llm-service.vercel.app/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Priya and Arun paid 300 rupees each yesterday."}'
```

---

## Project Structure

```text
├── main.py                         # FastAPI server (/chat, /extract, /answer, /health, UI)
├── llm.py                          # Schemas, TTL cache, fallback router, embeddings
├── rag.py                          # Hybrid BM25+Vector RRF, reranker, gate, citations
├── ingest.py                       # Laptop parser comparison & embedding generator
├── eval.py                         # 30-question Baseline vs Improved evaluator & CI gate
├── test_app.py                     # Unit tests (pytest)
├── golden.json                     # 30-question golden evaluation set
├── report.md                       # Baseline vs Improved evaluation report
├── chunks.json / vectors.npy       # Committed document chunks & 2,048d embeddings
├── docs/                           # Domain reference PDF & CI run screenshots
├── static/                         # Claude/ChatGPT-style Chat, Docs & Extract UI
├── .github/workflows/eval.yml      # GitHub Actions CI eval gate
├── requirements.txt                # Cloud runtime dependencies
├── requirements-ingest.txt         # Offline laptop PDF/OCR parser dependencies
├── vercel.json / Dockerfile
└── .env.example
```

## Run Locally & Deploy

```bash
pip install -r requirements.txt
cp .env.example .env   # Add GEMINI_API_KEY, GROQ_API_KEY, NVIDIA_API_KEY
uvicorn main:app --reload --port 8000
```

- **Unit tests:** `pytest -v test_app.py`
- **Offline ingestion:** `pip install -r requirements-ingest.txt && python3 ingest.py`
- **Full 30-question eval:** `python3 eval.py`
- **CI gate check:** `python3 eval.py --n 10 --min-score 0.70`
