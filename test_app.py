from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi.testclient import TestClient

import llm
import main as app_main
from llm import ExtractValidationError, PaymentItem, ProviderError, extract_structured, get_model_name, stream_chat

load_dotenv(Path(__file__).resolve().parent / ".env")


# ---------------------------------------------------------------------------
# Unit tests (run with: pytest -v test_app.py)
# ---------------------------------------------------------------------------

def test_extract_fallback_and_cache(monkeypatch):
    calls: list[str] = []

    async def fake_extract(client, provider: str, text: str) -> list[PaymentItem]:
        calls.append(provider)
        if provider == "gemini":
            raise ProviderError("gemini", "429 rate limited", status_code=429)
        return [PaymentItem(name="Rahul", amount=500, currency="INR", date="2026-12-03")]

    monkeypatch.setattr(llm, "extract_structured", fake_extract)

    with TestClient(app_main.app) as client:
        r1 = client.post("/extract", json={"text": "Rahul paid 500 rupees on 3 Dec"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["name"] == "Rahul"
        assert b1["amount"] == 500
        assert b1["currency"] == "INR"
        assert b1["date"] == "2026-12-03"
        assert len(b1["payments"]) == 1
        assert b1["provider"] == "groq"
        assert b1["cached"] is False
        assert b1["fallback_chain"] == ["gemini", "groq"]

        # Identical second request (with extra spaces/casing) must hit cache with 0 provider calls
        r2 = client.post("/extract", json={"text": "  rahul PAID  500 rupees on 3 dec "})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert calls == ["gemini", "groq"]


def test_extract_rejects_impossible_date_and_bypasses_time_cache(monkeypatch):
    async def fake_bad_date(client, provider: str, text: str) -> list[PaymentItem]:
        raise ExtractValidationError("Invalid extracted field: day is out of range for month")

    monkeypatch.setattr(llm, "extract_structured", fake_bad_date)
    with TestClient(app_main.app) as client:
        bad = client.post("/extract", json={"text": "Rahul paid 500 rupees on 30 February 2026."})
        assert bad.status_code == 422

    stream_calls = 0

    async def fake_stream(client, provider: str, message: str, history=None, system_prompt=None):
        nonlocal stream_calls
        stream_calls += 1
        yield "12:00 UTC"

    monkeypatch.setattr(llm, "stream_chat", fake_stream)
    with TestClient(app_main.app) as client:
        t1 = client.post("/chat", json={"message": "What is the time now?", "stream": False})
        t2 = client.post("/chat", json={"message": "What is the time now?", "stream": False})
        assert t1.json()["cached"] is False
        assert t2.json()["cached"] is False
        assert stream_calls == 2


def test_chat_stream_fallback_and_cache(monkeypatch):
    calls: list[str] = []

    async def fake_stream(client, provider: str, message: str, history=None, system_prompt=None):
        calls.append(provider)
        if provider == "gemini":
            raise ProviderError("gemini", "timeout")
        if provider == "groq":
            raise ProviderError("groq", "503 unavailable", status_code=503)
        for tok in ["Hello ", "from ", "NVIDIA!"]:
            yield tok

    monkeypatch.setattr(llm, "stream_chat", fake_stream)

    with TestClient(app_main.app) as client:
        with client.stream("POST", "/chat", json={"message": "Say hi"}) as resp:
            assert resp.status_code == 200
            raw = resp.read().decode("utf-8")

        assert '"provider": "nvidia"' in raw
        assert '"token": "Hello "' in raw
        assert '"cached": false' in raw
        assert calls == ["gemini", "groq", "nvidia"]

        with client.stream("POST", "/chat", json={"message": "Say hi"}) as resp2:
            assert resp2.status_code == 200
            raw2 = resp2.read().decode("utf-8")

        assert '"cached": true' in raw2
        assert calls == ["gemini", "groq", "nvidia"]


def test_circuit_breaker_prioritizes_healthy_provider(monkeypatch):
    calls: list[str] = []

    async def fake_extract(client, provider: str, text: str) -> list[PaymentItem]:
        calls.append(provider)
        if provider == "gemini":
            raise ProviderError("gemini", "down")
        return [PaymentItem(name="Asha", amount=100, date="2026-12-10")]

    monkeypatch.setattr(llm, "extract_structured", fake_extract)

    with TestClient(app_main.app) as client:
        client.post("/extract", json={"text": "Asha paid 100 Today"})
        client.post("/extract", json={"text": "Asha paid 200 Tomorrow"})
        calls.clear()

        r3 = client.post("/extract", json={"text": "Asha paid 300 Friday"})
        assert r3.status_code == 200
        assert calls == ["groq"]
        assert client.get("/api/status").json()["providers"]["gemini"]["circuit_open"] is True


def test_ui_and_health_routes():
    with TestClient(app_main.app) as client:
        idx = client.get("/")
        assert idx.status_code == 200
        assert "C3 LLM" in idx.text
        assert "API Docs" not in idx.text
        assert "modeChatBtn" in idx.text
        assert "modeDocsBtn" in idx.text
        assert "modeExtractBtn" in idx.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/health").json()["status"] == "ok"


def test_answer_citations_rewrite_and_gate(monkeypatch):
    import rag

    calls: list[str] = []

    async def fake_embed(client, text: str) -> list[float]:
        # Return vector aligned with chunk index 0..end
        return [0.1] * 2048

    async def fake_complete(
        client,
        provider: str,
        prompt: str,
        system_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> tuple[str, int, int]:
        calls.append(system_prompt[:30])
        if "rewrite conversational" in system_prompt.lower():
            return "How many credits does 24BSMA201 have?", 15, 10
        if "relevance reranker" in system_prompt.lower():
            if "quantum gravity" in prompt.lower():
                return '{"scores": [{"id": "c_14", "score": 0.05}]}', 40, 15
            return '{"scores": [{"id": "c_14", "score": 0.96}]}', 40, 15
        # Simulate model citing valid [p.6] AND hallucinated [p.99]
        return "24BSMA201 has 4 credits [p.6] and extra [p.99].", 100, 20

    monkeypatch.setattr(llm, "embed_query", fake_embed)
    monkeypatch.setattr(llm, "complete_with_usage", fake_complete)

    with TestClient(app_main.app) as client:
        # 1. Answerable follow-up with history -> rewrites, answers, and drops hallucinated [p.99]
        r1 = client.post(
            "/answer",
            json={
                "question": "What about its credits?",
                "history": [
                    {"role": "user", "content": "What is 24BSMA201?"},
                    {"role": "assistant", "content": "Discrete Structures [p.6]."},
                ],
            },
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["found"] is True
        assert "4 credits" in b1["answer"]
        pages = [c["page"] for c in b1["citations"]]
        assert 6 in pages
        assert 99 not in pages

        # 2. Unanswerable -> gated before answer LLM (calls only reranker, not answer generator)
        calls.clear()
        r2 = client.post("/answer", json={"question": "What is the recipe for quantum gravity soup?"})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["found"] is False
        assert b2["citations"] == []
        assert "I don't know" in b2["answer"]
        assert len(calls) == 1  # Only reranker ran; answer LLM skipped by gate


# ---------------------------------------------------------------------------
# Live benchmark + sample runner (run with: python3 test_app.py --live)
# ---------------------------------------------------------------------------

async def _bench_providers() -> None:
    prompts = [
        "In 1 short sentence, explain why caching helps an LLM server.",
        "What is 17 multiplied by 24? Reply with only the number.",
    ]
    sample_extract = "Rahul paid 500 rupees on 3 Dec"
    timeout = float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "30"))

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
        rows = []
        for provider in ("gemini", "groq", "nvidia"):
            ttfts, totals, chat_err = [], [], None
            for p in prompts:
                t0 = time.perf_counter()
                first = None
                chunks = []
                try:
                    async for ch in stream_chat(client, provider, p):
                        if ch.strip() and first is None:
                            first = time.perf_counter() - t0
                        chunks.append(ch)
                    tot = time.perf_counter() - t0
                    if not "".join(chunks).strip():
                        raise RuntimeError("Empty stream")
                    ttfts.append(first or tot)
                    totals.append(tot)
                except Exception as exc:
                    chat_err = str(exc)
                    break

            t1 = time.perf_counter()
            ext_err, ext_json = None, None
            try:
                res = await extract_structured(client, provider, sample_extract)
                ext_tot = time.perf_counter() - t1
                ext_json = [p.model_dump(mode="json") for p in res]
            except Exception as exc:
                ext_tot = time.perf_counter() - t1
                ext_err = str(exc)

            rows.append({
                "provider": provider,
                "model": get_model_name(provider),
                "ttft": round(sum(ttfts) / len(ttfts), 2) if ttfts and not chat_err else None,
                "chat_tot": round(sum(totals) / len(totals), 2) if totals and not chat_err else None,
                "ext_tot": round(ext_tot, 2) if not ext_err else None,
                "ext_json": ext_json,
                "err": chat_err or ext_err,
            })

    print("\n=== Provider Latency Benchmark ===")
    print("| Provider | Model | Chat TTFT | Chat Total | Extract Total | Status |")
    print("| :--- | :--- | :---: | :---: | :---: | :--- |")
    for r in rows:
        print(
            f"| {r['provider']} | `{r['model']}` | "
            f"{(str(r['ttft']) + 's') if r['ttft'] else 'ERR'} | "
            f"{(str(r['chat_tot']) + 's') if r['chat_tot'] else 'ERR'} | "
            f"{(str(r['ext_tot']) + 's') if r['ext_tot'] else 'ERR'} | "
            f"{'OK' if not r['err'] else r['err']} |"
        )


def _run_live_samples() -> None:
    print("\n=== Live Sample Endpoint Tests ===")
    with TestClient(app_main.app) as client:
        # Sample 1: /chat (live) vs /chat (cached repeat)
        r1 = client.post("/chat", json={"message": "Give a 1-line summary of what FastAPI is.", "stream": False})
        print("Sample 1 (/chat miss):", json.dumps(r1.json(), ensure_ascii=False))
        r2 = client.post("/chat", json={"message": "Give a 1-line summary of what FastAPI is.", "stream": False})
        print("Sample 2 (/chat hit) :", json.dumps(r2.json(), ensure_ascii=False))

        # Sample 3 & 4: /extract on messy texts + cache hit
        for txt in [
            "Rahul paid 500 rupees on 3 Dec",
            "Invoice settled by Priya Sharma for $1,250.00 on 2026-11-18 via UPI",
            "Rahul paid 500 rupees on 3 Dec",
        ]:
            rx = client.post("/extract", json={"text": txt})
            print(f"Sample /extract ({txt!r}):", json.dumps(rx.json(), ensure_ascii=False))

        # Sample 5: Streaming SSE /chat
        with client.stream("POST", "/chat", json={"message": "Count 1 to 5 separated by commas."}) as rs:
            raw_sse = rs.read().decode("utf-8")
        print("Sample 5 (/chat SSE):", raw_sse.strip().replace("\n", " | ")[:260])


if __name__ == "__main__":
    if "--live" in sys.argv:
        asyncio.run(_bench_providers())
        _run_live_samples()
    else:
        import pytest
        raise SystemExit(pytest.main(["-v", __file__]))

