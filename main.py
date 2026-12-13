from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from llm import (
    ChatRequest,
    ChatResponse,
    ExtractRequest,
    ExtractResponse,
    ExtractValidationError,
    FallbackRouter,
    ProviderError,
    TTLCache,
)
from rag import AnswerRequest, AnswerResponse, DocumentStore, answer_question

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env")


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    timeout_s = float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "20"))
    ttl_s = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    max_items = int(os.getenv("CACHE_MAX_ITEMS", "500"))
    cooldown_s = float(os.getenv("CIRCUIT_BREAKER_COOLDOWN_SECONDS", "60"))

    client = httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s, connect=10.0),
        headers={"User-Agent": "C3-Labs-LLM-Service/1.0"},
    )
    app.state.router = FallbackRouter(
        client=client,
        cache=TTLCache(max_items=max_items, ttl_seconds=ttl_s),
        cooldown_seconds=cooldown_s,
    )
    app.state.doc_store = DocumentStore.load()
    try:
        yield
    finally:
        await client.aclose()


app = FastAPI(
    title="C3 Labs M1 LLM Service",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_router(request: Request) -> FallbackRouter:
    return request.app.state.router


@app.get("/")
async def serve_ui():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({"service": "C3 Labs M1 LLM Service", "status": "ok"})


@app.get("/health")
async def health(request: Request):
    snapshot = _get_router(request).status_snapshot()
    return {"status": "ok", "fallback_order": snapshot["order"], "cache": snapshot["cache"]}


@app.get("/api/status")
async def api_status(request: Request):
    return _get_router(request).status_snapshot()


@app.post("/api/cache/clear")
async def clear_cache(request: Request):
    return {"cleared": await _get_router(request).cache.clear()}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest, request: Request):
    router = _get_router(request)
    if not payload.stream:
        try:
            return await router.chat_once(payload)
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def event_generator():
        async for event in router.chat_stream_events(payload):
            yield f"event: {event['event']}\ndata: {json.dumps(event['data'], ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.post("/extract", response_model=ExtractResponse)
async def extract_endpoint(payload: ExtractRequest, request: Request):
    try:
        return await _get_router(request).extract(payload)
    except ExtractValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/answer", response_model=AnswerResponse)
async def answer_endpoint(payload: AnswerRequest, request: Request):
    router = _get_router(request)
    store: DocumentStore = request.app.state.doc_store
    try:
        return await answer_question(router, store, payload)
    except ProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
