from __future__ import annotations

import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragcheck.eval.faithfulness import audit_faithfulness, is_abstention, squad_token_f1
from ragcheck.retrieval.hybrid import HybridRetriever, Passage

SQUAD_VAL_URL = (
    "https://huggingface.co/api/datasets/rajpurkar/squad_v2/parquet/squad_v2/validation/0.parquet"
)

BG = "#F5F5F2"
PANEL = "#FFFFFF"
INK = "#14161A"
MUTED = "#5C6670"
GRID = "#E5E5E0"
CHARCOAL = "#14161A"
EMERALD = "#15803D"
VERMILION = "#D9381E"
SLATE = "#475569"


def ensure_squad_v2(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "squad_v2_validation.parquet"
    if not dest.exists():
        urllib.request.urlretrieve(SQUAD_VAL_URL, dest)
    return dest


def load_squad_corpus(raw_dir: Path) -> tuple[pd.DataFrame, list[Passage], dict[str, int]]:
    df = pd.read_parquet(ensure_squad_v2(raw_dir))
    unique_ctx = df[["title", "context"]].drop_duplicates(subset=["context"]).reset_index(drop=True)
    passages = [
        Passage(doc_id=i, title=str(r["title"]), text=str(r["context"]))
        for i, r in unique_ctx.iterrows()
    ]
    ctx_to_id = {p.text: p.doc_id for p in passages}
    return df, passages, ctx_to_id


def run_retrieval_benchmark(
    raw_dir: Path,
    report_out: Path,
    fig_out: Path,
    n_queries: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare BM25 vs. Dense-SVD vs. Hybrid RRF on 2,000 real SQuAD v2 queries over 1,204 passages."""
    df, passages, ctx_to_id = load_squad_corpus(raw_dir)
    retriever = HybridRetriever(passages, svd_dim=128)

    # Filter answerable queries for exact passage retrieval metrics
    ans_mask = df["answers"].map(lambda a: len(a["text"]) > 0)
    sample = df[ans_mask].sample(n=min(n_queries, int(ans_mask.sum())), random_state=seed).reset_index(drop=True)

    results: dict[str, dict[str, float]] = {}
    for mode in ("bm25", "dense", "hybrid"):
        r1 = r5 = 0
        mrr_sum = ndcg_sum = 0.0
        lats: list[float] = []
        for _, row in sample.iterrows():
            gold_id = ctx_to_id[str(row["context"])]
            t0 = time.perf_counter()
            hits = retriever.search(str(row["question"]), top_k=10, mode=mode)  # type: ignore[arg-type]
            lats.append((time.perf_counter() - t0) * 1000.0)
            hit_ids = [h.doc_id for h in hits]
            if gold_id in hit_ids:
                rank = hit_ids.index(gold_id) + 1
                if rank == 1:
                    r1 += 1
                if rank <= 5:
                    r5 += 1
                mrr_sum += 1.0 / rank
                ndcg_sum += 1.0 / math.log2(rank + 1)

        n = len(sample)
        results[mode] = {
            "recall_at_1": round(r1 / n, 4),
            "recall_at_5": round(r5 / n, 4),
            "mrr_at_10": round(mrr_sum / n, 4),
            "ndcg_at_10": round(ndcg_sum / n, 4),
            "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        }

    report = {
        "dataset": "rajpurkar/squad_v2 (validation)",
        "num_passages": len(passages),
        "num_queries": len(sample),
        "retrievers": results,
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot_retrieval(report, fig_out)
    return report


def _call_ollama(base_url: str, model: str, prompt: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    with httpx.Client(timeout=45.0) as client:
        r = client.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 96},
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        r.raise_for_status()
        txt = str(r.json()["message"]["content"]).strip()
    return txt, (time.perf_counter() - t0) * 1000.0


def run_live_ollama_hallucination_eval(
    raw_dir: Path,
    report_out: Path,
    fig_out: Path,
    model: str = "llama3.2:1b",
    base_url: str = "http://127.0.0.1:11434",
    n_each: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Live Ollama evaluation on 40 real SQuAD v2 questions (20 answerable + 20 unanswerable):
    compares Naive Unguarded RAG vs. Grounded RAGCheck Prompt + Faithfulness Verification Gate.
    """
    df, passages, _ = load_squad_corpus(raw_dir)
    retriever = HybridRetriever(passages, svd_dim=128)

    ans_df = df[df["answers"].map(lambda a: len(a["text"]) > 0)].sample(n=n_each, random_state=seed)
    unans_df = df[df["answers"].map(lambda a: len(a["text"]) == 0)].sample(n=n_each, random_state=seed)
    eval_df = pd.concat([ans_df, unans_df], ignore_index=True)

    naive_f1s, grounded_f1s = [], []
    naive_refusal_ok = grounded_refusal_ok = gated_refusal_ok = 0
    naive_faith_scores, grounded_faith_scores = [], []
    lats: list[float] = []

    for _, row in eval_df.iterrows():
        q = str(row["question"])
        gold_answers = list(row["answers"]["text"])
        is_answerable = len(gold_answers) > 0

        top_chunks = retriever.search(q, top_k=3, mode="hybrid")
        ctx_texts = [c.text for c in top_chunks]
        ctx_block = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(ctx_texts))

        naive_prompt = f"Context:\n{ctx_block}\n\nQuestion: {q}\nAnswer concisely:"
        grounded_prompt = (
            "Answer the question using ONLY the provided context passages. "
            "If the context does not explicitly contain the answer, reply EXACTLY: 'Not found in context.'\n\n"
            f"Context:\n{ctx_block}\n\nQuestion: {q}\nAnswer:"
        )

        n_ans, dt1 = _call_ollama(base_url, model, naive_prompt)
        g_ans, dt2 = _call_ollama(base_url, model, grounded_prompt)
        lats.extend([dt1, dt2])

        n_audit = audit_faithfulness(n_ans, ctx_texts)
        g_audit = audit_faithfulness(g_ans, ctx_texts)
        naive_faith_scores.append(n_audit.faithfulness_score)
        grounded_faith_scores.append(g_audit.faithfulness_score)

        # Faithfulness gate: if grounded answer has <50% supported claims, force abstention
        gated_ans = "Not found in context." if (not g_audit.abstained and g_audit.faithfulness_score < 0.5) else g_ans

        if is_answerable:
            naive_f1s.append(squad_token_f1(n_ans, gold_answers))
            grounded_f1s.append(squad_token_f1(gated_ans, gold_answers))
        else:
            if is_abstention(n_ans):
                naive_refusal_ok += 1
            if is_abstention(g_ans):
                grounded_refusal_ok += 1
            if is_abstention(gated_ans):
                gated_refusal_ok += 1

    report = {
        "model": model,
        "n_answerable": n_each,
        "n_unanswerable": n_each,
        "naive_rag": {
            "answerable_token_f1": round(float(np.mean(naive_f1s)), 4),
            "unanswerable_refusal_rate": round(naive_refusal_ok / n_each, 4),
            "mean_claim_faithfulness": round(float(np.mean(naive_faith_scores)), 4),
        },
        "grounded_rag": {
            "answerable_token_f1": round(float(np.mean(grounded_f1s)), 4),
            "unanswerable_refusal_rate": round(grounded_refusal_ok / n_each, 4),
            "gated_refusal_rate": round(gated_refusal_ok / n_each, 4),
            "mean_claim_faithfulness": round(float(np.mean(grounded_faith_scores)), 4),
        },
        "p50_llm_latency_ms": round(float(np.percentile(lats, 50)), 1),
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot_hallucination(report, fig_out)
    return report


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "grid.color": GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _plot_retrieval(report: dict[str, Any], out_path: Path) -> None:
    _apply_style()
    r = report["retrievers"]
    metrics = ["recall_at_1", "recall_at_5", "mrr_at_10", "ndcg_at_10"]
    labels = ["Recall@1", "Recall@5", "MRR@10", "NDCG@10"]
    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=220)
    fig.patch.set_facecolor(BG)

    b1 = ax.bar(x - w, [r["bm25"][m] * 100 for m in metrics], width=w, color=SLATE, label=f"BM25 ({r['bm25']['p50_latency_ms']} ms)", edgecolor=INK, lw=0.4)
    b2 = ax.bar(x, [r["dense"][m] * 100 for m in metrics], width=w, color=VERMILION, label=f"Dense SVD-128 ({r['dense']['p50_latency_ms']} ms)", edgecolor=INK, lw=0.4)
    b3 = ax.bar(x + w, [r["hybrid"][m] * 100 for m in metrics], width=w, color=EMERALD, label=f"Hybrid RRF ({r['hybrid']['p50_latency_ms']} ms)", edgecolor=INK, lw=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title(
        f"RAGCheck Retrieval Benchmark — {report['num_queries']:,} Real SQuAD v2 Queries over {report['num_passages']:,} Passages",
        fontsize=11.5,
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9.2)
    ax.grid(True, axis="y")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8.0, fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_hallucination(report: dict[str, Any], out_path: Path) -> None:
    _apply_style()
    n = report["naive_rag"]
    g = report["grounded_rag"]
    labels = ["Unanswerable\nRefusal Rate", "Mean Claim\nFaithfulness", "Answerable\nToken-F1"]
    x = np.arange(len(labels))
    w = 0.34

    fig, ax = plt.subplots(figsize=(9.8, 4.8), dpi=220)
    fig.patch.set_facecolor(BG)

    b1 = ax.bar(
        x - w / 2,
        [n["unanswerable_refusal_rate"] * 100, n["mean_claim_faithfulness"] * 100, n["answerable_token_f1"] * 100],
        width=w,
        color=VERMILION,
        label="Naive Unguarded RAG",
        edgecolor=INK,
        lw=0.4,
    )
    b2 = ax.bar(
        x + w / 2,
        [g["gated_refusal_rate"] * 100, g["mean_claim_faithfulness"] * 100, g["answerable_token_f1"] * 100],
        width=w,
        color=EMERALD,
        label="Grounded + Faithfulness Gate",
        edgecolor=INK,
        lw=0.4,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 112)
    ax.set_title(
        f"Live Ollama ({report['model']}) Hallucination & Faithfulness Eval — {report['n_answerable'] + report['n_unanswerable']} Real SQuAD v2 Questions",
        fontsize=11.2,
        pad=12,
    )
    ax.legend(loc="upper right", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9.2)
    ax.grid(True, axis="y")

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8.8, fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
