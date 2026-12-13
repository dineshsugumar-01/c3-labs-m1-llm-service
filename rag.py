from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

import llm
from llm import ChatMessage, FallbackRouter, ProviderError, TTLCache

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHUNKS_PATH = BASE_DIR / "chunks.json"
DEFAULT_VECTORS_PATH = BASE_DIR / "vectors.npy"
DEFAULT_RERANK_THRESHOLD = float(os.getenv("RERANK_THRESHOLD", "0.35"))

IDK_MESSAGE = "I don't know. I could not find this in the document."


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


class Citation(BaseModel):
    source: str
    page: int
    quote: str


class AnswerResponse(BaseModel):
    answer: str
    found: bool
    citations: list[Citation] = Field(default_factory=list)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class DocumentStore:
    """In-memory hybrid vector + BM25 store loaded from chunks.json and vectors.npy."""

    chunks: list[dict]
    vectors_norm: np.ndarray
    bm25: BM25Okapi
    embed_model: str

    @classmethod
    def load(
        cls,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        vectors_path: Path = DEFAULT_VECTORS_PATH,
    ) -> DocumentStore:
        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = payload["chunks"]
        vectors = np.load(vectors_path).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors_norm = vectors / norms
        tokenized = [_tokenize(c["text"]) for c in chunks]
        bm25 = BM25Okapi(tokenized)
        return cls(
            chunks=chunks,
            vectors_norm=vectors_norm,
            bm25=bm25,
            embed_model=payload.get("embed_model", ""),
        )

    def vector_search(self, query_vec: list[float], top_k: int = 20) -> list[tuple[int, float]]:
        q = np.array(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0:
            return []
        scores = self.vectors_norm @ (q / q_norm)
        order = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in order]

    def bm25_search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in order if scores[idx] > 0]

    def hybrid_rrf(self, query: str, query_vec: list[float], top_k: int = 20, k: int = 60) -> list[dict]:
        vec_hits = self.vector_search(query_vec, top_k=top_k)
        bm25_hits = self.bm25_search(query, top_k=top_k)

        rrf_scores: dict[int, float] = {}
        vec_map = {idx: score for idx, score in vec_hits}
        for rank, (idx, _) in enumerate(vec_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank)
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        candidates = []
        for idx in ranked_ids:
            c = dict(self.chunks[idx])
            c["_rrf_score"] = rrf_scores[idx]
            c["_vec_score"] = vec_map.get(idx, 0.0)
            candidates.append(c)
        return candidates


async def _call_router_text(
    router: FallbackRouter,
    prompt: str,
    system_prompt: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 800,
    json_mode: bool = False,
    preferred_provider: str = "auto",
) -> tuple[str, str, int, int]:
    """Run completion via Lab 1 fallback router with health tracking and token counts."""
    providers = router._ordered_providers(preferred_provider)
    errors: list[str] = []
    for provider in providers:
        try:
            text, tok_in, tok_out = await llm.complete_with_usage(
                router.client,
                provider,
                prompt,
                system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
            if not text:
                raise ProviderError(provider, f"{provider} returned empty response")
            router.health[provider].record_success()
            return text, provider, tok_in, tok_out
        except ProviderError as exc:
            router.health[provider].record_failure(str(exc), router.cooldown_seconds)
            errors.append(f"{provider}: {exc}")
    raise ProviderError("all", "All providers failed: " + " | ".join(errors))


async def rewrite_question(
    router: FallbackRouter,
    question: str,
    history: list[ChatMessage],
) -> tuple[str, int, int]:
    """Rewrite a follow-up question into a standalone search query using history."""
    if not history:
        return question.strip(), 0, 0

    history_lines = "\n".join(f"{m.role.upper()}: {m.content}" for m in history[-6:])
    prompt = (
        f"Conversation history:\n{history_lines}\n\n"
        f"Follow-up question: {question}\n\n"
        "Rewrite the follow-up question so it is completely self-contained for document search "
        "(resolve pronouns and implied subjects). Return ONLY the rewritten question."
    )
    sys_prompt = "You rewrite conversational follow-up questions into clear standalone search queries."
    rewritten, _, tok_in, tok_out = await _call_router_text(
        router, prompt, sys_prompt, temperature=0.0, max_tokens=120
    )
    return rewritten.strip().strip('"'), tok_in, tok_out


async def rerank_chunks(
    router: FallbackRouter,
    question: str,
    candidates: list[dict],
    top_k: int = 5,
) -> tuple[list[tuple[dict, float]], int, int]:
    """Score top RRF candidates jointly with the question and keep top 5."""
    if not candidates:
        return [], 0, 0

    pool = candidates[:8]
    formatted = []
    for c in pool:
        snippet = c["raw_text"][:950].replace("\n", " ")
        formatted.append(f"ID={c['id']} | p.{c['page']} | {c['section']} :: {snippet}")

    prompt = (
        f"Question: {question}\n\n"
        "Candidate chunks:\n" + "\n".join(formatted) + "\n\n"
        "Rate EVERY chunk from 0.0 to 1.0 on whether it contains concrete facts that answer the question "
        "(1.0 = directly answers it; 0.0 = unrelated or missing facts).\n"
        'Return ONLY compact JSON with the top 5 most relevant chunks (or empty list if none are relevant): '
        '{"top": [{"id": "c_1", "score": 0.9}, ...]}'
    )
    sys_prompt = (
        "You are a strict relevance reranker for RAG. "
        "Return ONLY valid JSON: {\"top\": [{\"id\": ..., \"score\": ...}]}. "
        "If none of the chunks contain facts answering the question, return {\"top\": [{\"id\": \"none\", \"score\": 0.0}]}."
    )
    raw, _, tok_in, tok_out = await _call_router_text(
        router, prompt, sys_prompt, temperature=0.0, max_tokens=450, json_mode=True
    )

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    score_map: dict[str, float] = {}
    parsed_ok = False
    if match:
        try:
            data = json.loads(match.group(0))
            items = data.get("top") if "top" in data else data.get("scores", [])
            if isinstance(items, list):
                parsed_ok = True
                for item in items:
                    cid = str(item.get("id", ""))
                    val = max(0.0, min(1.0, float(item.get("score", 0.0))))
                    score_map[cid] = val
        except Exception:
            parsed_ok = False

    if not parsed_ok:
        # Never falsely trip the gate on malformed reranker JSON: fall back to vector similarity
        scored = [(c, max(0.0, min(1.0, float(c.get("_vec_score", 0.0))))) for c in pool]
    else:
        scored = [(c, score_map.get(c["id"], 0.0)) for c in pool]

    scored.sort(key=lambda pair: (pair[1], pair[0].get("_rrf_score", 0.0)), reverse=True)
    return scored[:top_k], tok_in, tok_out


def _build_citations(answer_text: str, top_chunks: list[dict]) -> tuple[list[Citation], bool]:
    """Build verified citations strictly from the 5 sent chunks; drop hallucinated page numbers."""
    lowered = answer_text.strip().lower()
    if lowered.startswith(("i don't know", "i do not know", "i could not find this in the document")):
        return [], False

    sent_by_page: dict[int, list[dict]] = {}
    for c in top_chunks:
        sent_by_page.setdefault(int(c["page"]), []).append(c)

    cited_pages = [int(p) for p in re.findall(r"\[p\.?\s*(\d+)\]", answer_text, flags=re.IGNORECASE)]
    seen_pages: set[int] = set()
    citations: list[Citation] = []

    for page in cited_pages:
        if page in sent_by_page and page not in seen_pages:
            seen_pages.add(page)
            chunk = sent_by_page[page][0]
            citations.append(
                Citation(
                    source=chunk["source"],
                    page=page,
                    quote=chunk["raw_text"][:220].strip(),
                )
            )

    # Fallback: if model answered positively without [p.X] formatting, cite the #1 retrieved chunk
    if not citations and top_chunks:
        top = top_chunks[0]
        citations.append(
            Citation(
                source=top["source"],
                page=int(top["page"]),
                quote=top["raw_text"][:220].strip(),
            )
        )
    return citations, True


async def answer_question(
    router: FallbackRouter,
    store: DocumentStore,
    req: AnswerRequest,
    *,
    mode: Literal["improved", "baseline"] = "improved",
    rerank_threshold: float = DEFAULT_RERANK_THRESHOLD,
    use_cache: bool = True,
    return_trace: bool = False,
) -> AnswerResponse | tuple[AnswerResponse, dict]:
    """Execute the full M2 RAG pipeline (or baseline vector-only mode for eval)."""
    start = time.perf_counter()
    tok_in_total = 0
    tok_out_total = 0

    if mode == "baseline":
        standalone_q = req.question.strip()
        q_vec = await llm.embed_query(router.client, standalone_q)
        vec_hits = store.vector_search(q_vec, top_k=5)
        top_chunks = [dict(store.chunks[idx]) for idx, _ in vec_hits]
        best_score = vec_hits[0][1] if vec_hits else 0.0
    else:
        standalone_q, rw_in, rw_out = await rewrite_question(router, req.question, req.history)
        tok_in_total += rw_in
        tok_out_total += rw_out

        cache_key = TTLCache.make_key(
            "answer:v1",
            {"q": " ".join(standalone_q.split()).lower()},
        )
        if use_cache:
            cached = await router.cache.get(cache_key)
            if isinstance(cached, dict):
                resp = AnswerResponse.model_validate(cached)
                if return_trace:
                    return resp, {
                        "rewritten_question": standalone_q,
                        "top_pages": [c.page for c in resp.citations],
                        "best_rerank_score": 1.0,
                        "gated": not resp.found,
                        "cached": True,
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "latency_s": round(time.perf_counter() - start, 3),
                        "provider": "cache",
                    }
                return resp

        q_vec = await llm.embed_query(router.client, standalone_q)
        candidates = store.hybrid_rrf(standalone_q, q_vec, top_k=20)
        reranked, rr_in, rr_out = await rerank_chunks(router, standalone_q, candidates, top_k=5)
        tok_in_total += rr_in
        tok_out_total += rr_out

        top_chunks = [c for c, _ in reranked]
        best_score = reranked[0][1] if reranked else 0.0

        # Step 3: Gate — short-circuit without calling the Answer model
        if best_score < rerank_threshold:
            resp = AnswerResponse(answer=IDK_MESSAGE, found=False, citations=[])
            if use_cache:
                await router.cache.set(cache_key, resp.model_dump())
            if return_trace:
                return resp, {
                    "rewritten_question": standalone_q,
                    "top_pages": [int(c["page"]) for c in top_chunks],
                    "best_rerank_score": best_score,
                    "gated": True,
                    "cached": False,
                    "tokens_in": tok_in_total,
                    "tokens_out": tok_out_total,
                    "latency_s": round(time.perf_counter() - start, 3),
                    "provider": "gate",
                }
            return resp

    # Step 4: Numbered chunks prompt with strict grounding & [p.X] citation instruction
    numbered_blocks = []
    for idx, c in enumerate(top_chunks, start=1):
        numbered_blocks.append(
            f"[{idx}] (Source: {c['source']}, Page: [p.{c['page']}], Section: {c['section']})\n{c['raw_text']}"
        )

    ans_prompt = (
        f"Question: {standalone_q}\n\n"
        "Retrieved chunks:\n"
        + "\n\n".join(numbered_blocks)
        + "\n\nAnswer the question using ONLY the retrieved chunks above. "
        "Cite page numbers inline like [p.6]. "
        f'If the chunks do not contain the answer, reply strictly: "{IDK_MESSAGE}"'
    )
    ans_sys = (
        "You are a grounded document QA assistant. Answer concisely and accurately using ONLY the provided "
        "numbered chunks. Always cite supporting page numbers as [p.N]. Never invent facts or page numbers."
    )
    answer_text, provider, ans_in, ans_out = await _call_router_text(
        router, ans_prompt, ans_sys, temperature=0.1, max_tokens=500
    )
    tok_in_total += ans_in
    tok_out_total += ans_out

    # Step 5: Deterministic citations strictly from sent chunks
    citations, found = _build_citations(answer_text, top_chunks)
    if not found:
        answer_text = IDK_MESSAGE

    resp = AnswerResponse(answer=answer_text, found=found, citations=citations)
    if mode == "improved" and use_cache:
        await router.cache.set(cache_key, resp.model_dump())

    if return_trace:
        return resp, {
            "rewritten_question": standalone_q,
            "top_pages": [int(c["page"]) for c in top_chunks],
            "best_rerank_score": best_score,
            "gated": False,
            "cached": False,
            "tokens_in": tok_in_total,
            "tokens_out": tok_out_total,
            "latency_s": round(time.perf_counter() - start, 3),
            "provider": provider,
        }
    return resp
