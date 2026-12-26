from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ragcheck.benchmarks.squad_bench import load_squad_corpus
from ragcheck.eval.faithfulness import audit_faithfulness, is_abstention
from ragcheck.retrieval.hybrid import Passage
from ragcheck.retrieval.scaled_engine import ScaledRetrievalEngine


def _resolve_frontend_dist() -> Path:
    return Path(__file__).resolve().parents[3] / "frontend" / "dist"


def create_app(
    raw_dir: Path = Path("data/raw"),
    passages_override: list[Passage] | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
    ollama_model: str = "llama3.2:1b",
) -> Starlette:
    samples_list: list[dict[str, Any]] = []
    if passages_override is not None:
        passages = passages_override
    else:
        df, passages, _ = load_squad_corpus(raw_dir)
        ans = df[df["answers"].map(lambda a: len(a["text"]) > 0)].sample(n=6, random_state=42)
        unans = df[df["answers"].map(lambda a: len(a["text"]) == 0)].sample(n=6, random_state=42)
        for _, r in ans.iterrows():
            samples_list.append({"question": str(r["question"]), "answerable": True, "title": str(r["title"])})
        for _, r in unans.iterrows():
            samples_list.append({"question": str(r["question"]), "answerable": False, "title": str(r["title"])})

    retriever = ScaledRetrievalEngine(passages)
    reranker_path = raw_dir.parent / "stage2_reranker.joblib"
    retriever.load_reranker(reranker_path)
    counters = {"queries_total": 0, "abstained_total": 0, "gated_total": 0}

    async def health(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "passages": len(passages),
                "reranker_loaded": retriever._reranker is not None,
                "ollama_model": ollama_model,
            }
        )

    async def samples(_: Request) -> JSONResponse:
        return JSONResponse({"samples": samples_list})

    async def benchmarks(_: Request) -> JSONResponse:
        out: dict[str, Any] = {}
        for key, fname in [
            ("retrieval", "retrieval_report.json"),
            ("scaled_20k", "scaled_20k_report.json"),
            ("ollama", "ollama_hallucination_report.json"),
        ]:
            p = raw_dir.parent / fname
            if p.exists():
                out[key] = json.loads(p.read_text(encoding="utf-8"))
        return JSONResponse(out)

    async def search(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        query = str(body.get("query", "")).strip()
        if not query or len(query) > 2000:
            return JSONResponse({"error": "query is required (max 2000 chars)"}, status_code=400)
        mode = str(body.get("mode", "reranked"))
        if mode not in ("bm25", "tfidf", "dense", "weighted_rrf", "hybrid", "reranked"):
            return JSONResponse({"error": "Invalid mode"}, status_code=400)
        try:
            top_k = max(1, min(int(body.get("top_k", 5)), 10))
        except (TypeError, ValueError):
            return JSONResponse({"error": "top_k must be an integer"}, status_code=400)
        t0 = time.perf_counter()
        chunks = retriever.search(query, top_k=top_k, mode=mode)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return JSONResponse({"mode": mode, "latency_ms": dt_ms, "chunks": [asdict(c) for c in chunks]})

    async def ask(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        query = str(body.get("query", "")).strip()
        if not query or len(query) > 2000:
            return JSONResponse({"error": "query is required (max 2000 chars)"}, status_code=400)
        mode = str(body.get("mode", "reranked"))
        if mode not in ("bm25", "tfidf", "dense", "weighted_rrf", "hybrid", "reranked"):
            mode = "reranked"
        grounded = bool(body.get("grounded", True))

        t0 = time.perf_counter()
        chunks = retriever.search(query, top_k=3, mode=mode)  # type: ignore[arg-type]
        ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ctx_texts = [c.text for c in chunks]
        ctx_block = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(ctx_texts))

        if grounded:
            prompt = (
                "Answer the question using ONLY the provided context passages. "
                "If the context does not explicitly contain the answer, reply EXACTLY: 'Not found in context.'\n\n"
                f"Context:\n{ctx_block}\n\nQuestion: {query}\nAnswer:"
            )
        else:
            prompt = f"Context:\n{ctx_block}\n\nQuestion: {query}\nAnswer concisely:"

        llm_source = f"ollama/{ollama_model}"
        t1 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                r = await client.post(
                    f"{ollama_url.rstrip('/')}/api/chat",
                    json={
                        "model": ollama_model,
                        "stream": False,
                        "options": {"temperature": 0.0, "num_predict": 110},
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                r.raise_for_status()
                answer = str(r.json()["message"]["content"]).strip()
        except Exception:
            llm_source = "extractive_fallback"
            answer = chunks[0].text.split(".")[0].strip() + "." if chunks else "Not found in context."
        llm_ms = round((time.perf_counter() - t1) * 1000.0, 1)

        audit = audit_faithfulness(answer, ctx_texts)
        gated = bool(grounded and not audit.abstained and audit.faithfulness_score < 0.5)
        final_answer = "Not found in context." if gated else answer
        counters["queries_total"] += 1
        if gated:
            counters["gated_total"] += 1
        if is_abstention(final_answer):
            counters["abstained_total"] += 1

        return JSONResponse(
            {
                "query": query,
                "mode": mode,
                "grounded_prompt": grounded,
                "llm_source": llm_source,
                "retrieval_ms": ret_ms,
                "llm_ms": llm_ms,
                "raw_answer": answer,
                "final_answer": final_answer,
                "gated_to_abstain": gated,
                "abstained": is_abstention(final_answer),
                "faithfulness": asdict(audit),
                "chunks": [asdict(c) for c in chunks],
            }
        )

    async def compare(request: Request) -> JSONResponse:
        """Retrieve once and compare Naive Unguarded RAG vs. Grounded + Faithfulness-Gated RAG."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        query = str(body.get("query", "")).strip()
        if not query or len(query) > 2000:
            return JSONResponse({"error": "query is required (max 2000 chars)"}, status_code=400)
        mode = str(body.get("mode", "reranked"))
        if mode not in ("bm25", "tfidf", "dense", "weighted_rrf", "hybrid", "reranked"):
            mode = "reranked"

        t0 = time.perf_counter()
        chunks = retriever.search(query, top_k=3, mode=mode)
        ret_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ctx_texts = [c.text for c in chunks]
        ctx_block = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(ctx_texts))

        naive_prompt = f"Context:\n{ctx_block}\n\nQuestion: {query}\nAnswer concisely:"
        grounded_prompt = (
            "Answer the question using ONLY the provided context passages. "
            "If the context does not explicitly contain the answer, reply EXACTLY: 'Not found in context.'\n\n"
            f"Context:\n{ctx_block}\n\nQuestion: {query}\nAnswer:"
        )

        async def _gen(prompt_txt: str, fallback_txt: str) -> tuple[str, float, str]:
            ts = time.perf_counter()
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    r = await client.post(
                        f"{ollama_url.rstrip('/')}/api/chat",
                        json={
                            "model": ollama_model,
                            "stream": False,
                            "options": {"temperature": 0.0, "num_predict": 110},
                            "messages": [{"role": "user", "content": prompt_txt}],
                        },
                    )
                    r.raise_for_status()
                    return str(r.json()["message"]["content"]).strip(), round((time.perf_counter() - ts) * 1000.0, 1), f"ollama/{ollama_model}"
            except Exception:
                return fallback_txt, round((time.perf_counter() - ts) * 1000.0, 1), "extractive_fallback"

        fb = chunks[0].text.split(".")[0].strip() + "." if chunks else "Not found in context."
        naive_raw, naive_ms, src1 = await _gen(naive_prompt, fb)
        grounded_raw, grounded_ms, src2 = await _gen(grounded_prompt, "Not found in context.")

        naive_audit = audit_faithfulness(naive_raw, ctx_texts)
        grounded_audit = audit_faithfulness(grounded_raw, ctx_texts)
        gated = bool(not grounded_audit.abstained and grounded_audit.faithfulness_score < 0.5)
        grounded_final = "Not found in context." if gated else grounded_raw

        counters["queries_total"] += 2
        if gated:
            counters["gated_total"] += 1
        if is_abstention(grounded_final):
            counters["abstained_total"] += 1

        return JSONResponse(
            {
                "query": query,
                "mode": mode,
                "llm_source": src2 if src2 == src1 else src1,
                "retrieval_ms": ret_ms,
                "chunks": [asdict(c) for c in chunks],
                "naive": {
                    "llm_ms": naive_ms,
                    "answer": naive_raw,
                    "abstained": is_abstention(naive_raw),
                    "faithfulness": asdict(naive_audit),
                },
                "grounded": {
                    "llm_ms": grounded_ms,
                    "raw_answer": grounded_raw,
                    "final_answer": grounded_final,
                    "gated_to_abstain": gated,
                    "abstained": is_abstention(grounded_final),
                    "faithfulness": asdict(grounded_audit),
                },
            }
        )

    async def metrics(_: Request) -> PlainTextResponse:
        lines = [
            "# HELP ragcheck_passages_indexed Total indexed corpus passages",
            "# TYPE ragcheck_passages_indexed gauge",
            f"ragcheck_passages_indexed {len(passages)}",
            "# HELP ragcheck_queries_total Total /api/ask queries processed",
            "# TYPE ragcheck_queries_total counter",
            f"ragcheck_queries_total {counters['queries_total']}",
            "# HELP ragcheck_abstained_total Total queries abstained cleanly",
            "# TYPE ragcheck_abstained_total counter",
            f"ragcheck_abstained_total {counters['abstained_total']}",
            "# HELP ragcheck_gated_hallucinations_total Total ungrounded answers blocked by faithfulness gate",
            "# TYPE ragcheck_gated_hallucinations_total counter",
            f"ragcheck_gated_hallucinations_total {counters['gated_total']}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    dist_dir = _resolve_frontend_dist()

    async def serve_spa(_: Request) -> HTMLResponse | FileResponse:
        idx = dist_dir / "index.html"
        if idx.exists():
            return FileResponse(idx)
        return HTMLResponse("<h1>RAGCheck UI not built yet.</h1>")

    routes: list[Any] = [
        Route("/api/health", health),
        Route("/api/samples", samples),
        Route("/api/benchmarks", benchmarks),
        Route("/api/search", search, methods=["POST"]),
        Route("/api/ask", ask, methods=["POST"]),
        Route("/api/compare", compare, methods=["POST"]),
        Route("/metrics", metrics),
    ]
    if (dist_dir / "assets").exists():
        routes.append(Mount("/assets", app=StaticFiles(directory=dist_dir / "assets"), name="assets"))
    routes.append(Route("/", serve_spa))
    routes.append(Route("/{path:path}", serve_spa))

    return Starlette(routes=routes)
