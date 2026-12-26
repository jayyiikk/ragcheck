from __future__ import annotations

import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ragcheck.retrieval.hybrid import Passage, RetrievedChunk, tokenize

SQUAD_TRAIN_URL = (
    "https://huggingface.co/api/datasets/rajpurkar/squad_v2/parquet/squad_v2/train/0.parquet"
)
SQUAD_VAL_URL = (
    "https://huggingface.co/api/datasets/rajpurkar/squad_v2/parquet/squad_v2/validation/0.parquet"
)


class ScaledRetrievalEngine:
    """Vectorized CSR-matrix retrieval engine designed for 20,000+ passages:
    - Stage 1A: Vectorized Okapi BM25 via scipy.sparse CSR matrix multiply
    - Stage 1B: L2-normalized Word+Bigram TF-IDF cosine search
    - Stage 1C: Weighted RRF (0.70 BM25 + 0.30 TF-IDF)
    - Stage 2: Trained 6-feature cross-feature reranker over top-20 candidates
    """

    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self._n = len(passages)
        self._title_tokens = [set(tokenize(p.title)) for p in passages]
        self._text_tokens = [set(tokenize(p.text)) for p in passages]
        self._text_bigrams = [self._bigrams(tokenize(p.text)) for p in passages]
        self._doc_word_lens = np.array([max(1, len(t)) for t in self._text_tokens], dtype=np.float32)

        corpus = [f"{p.title} {p.text}" for p in passages]

        # Stage 1A: Vectorized CSR Okapi BM25 matrix
        self._bm25_vec = CountVectorizer(token_pattern=r"[a-zA-Z0-9]+", lowercase=True, min_df=2 if self._n >= 50 else 1)
        tf_mat = self._bm25_vec.fit_transform(corpus).tocsr().astype(np.float32)
        df = np.bincount(tf_mat.indices, minlength=tf_mat.shape[1]).astype(np.float32)
        self._idf = np.log((self._n - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        dl = np.asarray(tf_mat.sum(axis=1)).ravel().astype(np.float32)
        avgdl = float(np.mean(dl)) if self._n > 0 else 1.0

        # Precompute BM25 document weights in CSR format so query scoring is 1 sparse matvec!
        rows, cols = tf_mat.nonzero()
        vals = tf_mat.data
        denom = vals + k1 * (1.0 - b + b * (dl[rows] / max(avgdl, 1.0)))
        bm25_vals = self._idf[cols] * (vals * (k1 + 1.0)) / denom
        self._bm25_mat = sparse.csr_matrix((bm25_vals, (rows, cols)), shape=tf_mat.shape, dtype=np.float32)

        # Stage 1B: L2-normalized word+bigram TF-IDF matrix
        self._tfidf_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2 if self._n >= 50 else 1,
            max_features=80000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self._tfidf_mat = self._tfidf_vec.fit_transform(corpus).tocsr()

        # Optional Stage-2 reranker weights (trained on SQuAD train pairs)
        self._reranker: LogisticRegression | None = None

    @staticmethod
    def _bigrams(toks: list[str]) -> set[tuple[str, str]]:
        return set(zip(toks, toks[1:])) if len(toks) > 1 else set()

    def _scores_bm25(self, query: str) -> np.ndarray:
        q_bin = (self._bm25_vec.transform([query]) > 0).astype(np.float32)
        return np.asarray(self._bm25_mat.dot(q_bin.T).toarray()).ravel()

    def _scores_tfidf(self, query: str) -> np.ndarray:
        q_vec = self._tfidf_vec.transform([query])
        return np.asarray(self._tfidf_mat.dot(q_vec.T).toarray()).ravel()

    def _top_k_indices(self, scores: np.ndarray, k: int) -> np.ndarray:
        k = min(k, len(scores))
        if k >= len(scores):
            return np.argsort(-scores)
        part = np.argpartition(-scores, k)[:k]
        return part[np.argsort(-scores[part])]

    def _pair_features(self, query: str, cand_ids: list[int], bm25_s: np.ndarray, tfidf_s: np.ndarray) -> np.ndarray:
        q_toks = tokenize(query)
        q_set = set(q_toks)
        q_bi = self._bigrams(q_toks)
        n_q = max(1, len(q_set))
        n_qbi = max(1, len(q_bi))
        max_bm25 = max(float(np.max(bm25_s[cand_ids])), 1e-6) if cand_ids else 1.0

        feats = np.zeros((len(cand_ids), 6), dtype=np.float32)
        for row_i, doc_i in enumerate(cand_ids):
            t_set = self._title_tokens[doc_i]
            d_set = self._text_tokens[doc_i]
            d_bi = self._text_bigrams[doc_i]
            feats[row_i, 0] = bm25_s[doc_i] / max_bm25
            feats[row_i, 1] = tfidf_s[doc_i]
            feats[row_i, 2] = len(q_set & t_set) / n_q
            feats[row_i, 3] = len(q_set & d_set) / n_q
            feats[row_i, 4] = len(q_bi & d_bi) / n_qbi
            feats[row_i, 5] = math.log1p(self._doc_word_lens[doc_i]) / 6.0
        return feats

    def fit_reranker(self, train_pairs: list[tuple[str, int]], top_pool: int = 15) -> None:
        """Train Stage-2 cross-feature reranker on (query, gold_doc_id) pairs."""
        X_list, y_list = [], []
        for q, gold_id in train_pairs:
            bm25_s = self._scores_bm25(q)
            tfidf_s = self._scores_tfidf(q)
            cands = list(dict.fromkeys(list(self._top_k_indices(bm25_s, top_pool)) + [gold_id]))
            feats = self._pair_features(q, cands, bm25_s, tfidf_s)
            labels = np.array([1 if c == gold_id else 0 for c in cands], dtype=np.int32)
            X_list.append(feats)
            y_list.append(labels)
        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        self._reranker = LogisticRegression(C=1.5, max_iter=300, random_state=42).fit(X, y)

    def retrieve_ids(self, query: str, top_k: int = 10, mode: str = "reranked") -> list[int]:
        bm25_s = self._scores_bm25(query)
        if mode == "bm25":
            return [int(i) for i in self._top_k_indices(bm25_s, top_k)]

        tfidf_s = self._scores_tfidf(query)
        if mode == "tfidf":
            return [int(i) for i in self._top_k_indices(tfidf_s, top_k)]

        # Weighted RRF (0.70 BM25 + 0.30 TF-IDF) over top-30 pool
        pool = min(30, self._n)
        b_top = self._top_k_indices(bm25_s, pool)
        t_top = self._top_k_indices(tfidf_s, pool)
        b_rank = {int(d): r + 1 for r, d in enumerate(b_top)}
        t_rank = {int(d): r + 1 for r, d in enumerate(t_top)}
        cands = list(set(b_rank) | set(t_rank))

        rrf_scores = {
            d: (0.70 / (60 + b_rank[d]) if d in b_rank else 0.0)
            + (0.30 / (60 + t_rank[d]) if d in t_rank else 0.0)
            for d in cands
        }
        cands.sort(key=lambda d: -rrf_scores[d])
        if mode == "weighted_rrf" or self._reranker is None:
            return cands[:top_k]

        # Stage-2 Reranker over top-20 weighted RRF candidates
        rerank_pool = cands[: min(20, len(cands))]
        feats = self._pair_features(query, rerank_pool, bm25_s, tfidf_s)
        probs = self._reranker.predict_proba(feats)[:, 1]
        order = np.argsort(-probs)
        return [rerank_pool[int(i)] for i in order[:top_k]]

    def search(self, query: str, top_k: int = 5, mode: str = "reranked") -> list[RetrievedChunk]:
        """Return full RetrievedChunk objects with calibrated scores and stage ranks."""
        bm25_s = self._scores_bm25(query)
        tfidf_s = self._scores_tfidf(query)
        pool = min(30, self._n)
        b_top = self._top_k_indices(bm25_s, pool)
        t_top = self._top_k_indices(tfidf_s, pool)
        b_rank = {int(d): r + 1 for r, d in enumerate(b_top)}
        t_rank = {int(d): r + 1 for r, d in enumerate(t_top)}

        if mode == "bm25":
            ids = [int(i) for i in b_top[:top_k]]
            return [
                RetrievedChunk(
                    doc_id=self.passages[i].doc_id,
                    title=self.passages[i].title,
                    text=self.passages[i].text,
                    score=round(float(bm25_s[i]), 4),
                    bm25_rank=b_rank.get(i),
                    dense_rank=t_rank.get(i),
                )
                for i in ids
            ]
        if mode in ("tfidf", "dense"):
            ids = [int(i) for i in t_top[:top_k]]
            return [
                RetrievedChunk(
                    doc_id=self.passages[i].doc_id,
                    title=self.passages[i].title,
                    text=self.passages[i].text,
                    score=round(float(tfidf_s[i]), 4),
                    bm25_rank=b_rank.get(i),
                    dense_rank=t_rank.get(i),
                )
                for i in ids
            ]

        cands = list(set(b_rank) | set(t_rank))
        rrf_scores = {
            d: (0.70 / (60 + b_rank[d]) if d in b_rank else 0.0)
            + (0.30 / (60 + t_rank[d]) if d in t_rank else 0.0)
            for d in cands
        }
        cands.sort(key=lambda d: -rrf_scores[d])
        if mode in ("weighted_rrf", "hybrid") or self._reranker is None:
            return [
                RetrievedChunk(
                    doc_id=self.passages[i].doc_id,
                    title=self.passages[i].title,
                    text=self.passages[i].text,
                    score=round(float(rrf_scores[i]), 5),
                    bm25_rank=b_rank.get(i),
                    dense_rank=t_rank.get(i),
                )
                for i in cands[:top_k]
            ]

        rerank_pool = cands[: min(20, len(cands))]
        feats = self._pair_features(query, rerank_pool, bm25_s, tfidf_s)
        probs = self._reranker.predict_proba(feats)[:, 1]
        order = np.argsort(-probs)
        return [
            RetrievedChunk(
                doc_id=self.passages[rerank_pool[int(idx)]].doc_id,
                title=self.passages[rerank_pool[int(idx)]].title,
                text=self.passages[rerank_pool[int(idx)]].text,
                score=round(float(probs[int(idx)]), 4),
                bm25_rank=b_rank.get(rerank_pool[int(idx)]),
                dense_rank=t_rank.get(rerank_pool[int(idx)]),
            )
            for idx in order[:top_k]
        ]

    def save_reranker(self, path: Path) -> None:
        if self._reranker is None:
            return
        import joblib

        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._reranker, path)

    def load_reranker(self, path: Path) -> bool:
        if not path.exists():
            return False
        import joblib

        self._reranker = joblib.load(path)
        return True


def run_20k_scaled_benchmark(
    raw_dir: Path,
    report_out: Path,
    fig_out: Path,
    n_train_rerank: int = 1500,
    n_eval_queries: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark CSR BM25, TF-IDF, Weighted RRF, and 2-Stage Reranker on 5,000 held-out SQuAD v2
    validation queries searching across all 20,233 combined Wikipedia passages (train + validation).
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    tr_path = raw_dir / "squad_v2_train.parquet"
    va_path = raw_dir / "squad_v2_validation.parquet"
    if not tr_path.exists():
        urllib.request.urlretrieve(SQUAD_TRAIN_URL, tr_path)
    if not va_path.exists():
        urllib.request.urlretrieve(SQUAD_VAL_URL, va_path)

    tr_df = pd.read_parquet(tr_path)
    va_df = pd.read_parquet(va_path)

    # Combine all unique passages from train + validation (20,233 passages!)
    all_ctx = (
        pd.concat([tr_df[["title", "context"]], va_df[["title", "context"]]], ignore_index=True)
        .drop_duplicates(subset=["context"])
        .reset_index(drop=True)
    )
    passages = [Passage(doc_id=i, title=str(r["title"]), text=str(r["context"])) for i, r in all_ctx.iterrows()]
    ctx_to_id = {p.text: p.doc_id for p in passages}

    t_idx0 = time.perf_counter()
    engine = ScaledRetrievalEngine(passages)
    index_s = round(time.perf_counter() - t_idx0, 2)

    # Train Stage-2 reranker strictly on SQuAD v2 train split (zero validation leakage!)
    tr_ans = tr_df[tr_df["answers"].map(lambda a: len(a["text"]) > 0)].sample(n=n_train_rerank, random_state=seed)
    train_pairs = [(str(r["question"]), ctx_to_id[str(r["context"])]) for _, r in tr_ans.iterrows()]
    t_rr0 = time.perf_counter()
    engine.fit_reranker(train_pairs)
    rerank_train_s = round(time.perf_counter() - t_rr0, 2)
    engine.save_reranker(report_out.parent / "stage2_reranker.joblib")

    # Evaluate on 5,000 held-out SQuAD v2 validation queries
    va_ans = va_df[va_df["answers"].map(lambda a: len(a["text"]) > 0)]
    eval_df = va_ans.sample(n=min(n_eval_queries, len(va_ans)), random_state=seed).reset_index(drop=True)

    results: dict[str, dict[str, float]] = {}
    for mode in ("bm25", "tfidf", "weighted_rrf", "reranked"):
        r1 = r5 = 0
        mrr_sum = ndcg_sum = 0.0
        lats: list[float] = []
        for _, row in eval_df.iterrows():
            gold_id = ctx_to_id[str(row["context"])]
            t0 = time.perf_counter()
            hit_ids = engine.retrieve_ids(str(row["question"]), top_k=10, mode=mode)
            lats.append((time.perf_counter() - t0) * 1000.0)
            if gold_id in hit_ids:
                rank = hit_ids.index(gold_id) + 1
                if rank == 1:
                    r1 += 1
                if rank <= 5:
                    r5 += 1
                mrr_sum += 1.0 / rank
                ndcg_sum += 1.0 / math.log2(rank + 1)

        n = len(eval_df)
        results[mode] = {
            "recall_at_1": round(r1 / n, 4),
            "recall_at_5": round(r5 / n, 4),
            "mrr_at_10": round(mrr_sum / n, 4),
            "ndcg_at_10": round(ndcg_sum / n, 4),
            "p50_latency_ms": round(float(np.percentile(lats, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        }

    report = {
        "dataset": "rajpurkar/squad_v2 (train + validation combined corpus)",
        "num_passages": len(passages),
        "num_eval_queries": len(eval_df),
        "reranker_train_queries": n_train_rerank,
        "index_build_s": index_s,
        "reranker_train_s": rerank_train_s,
        "retrievers": results,
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _plot_20k_benchmark(report, fig_out)
    return report


def _plot_20k_benchmark(report: dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#F5F5F2",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#E5E5E0",
            "axes.labelcolor": "#14161A",
            "xtick.color": "#5C6670",
            "ytick.color": "#5C6670",
            "text.color": "#14161A",
            "grid.color": "#E5E5E0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    r = report["retrievers"]
    metrics = ["recall_at_1", "recall_at_5", "mrr_at_10", "ndcg_at_10"]
    labels = ["Recall@1", "Recall@5", "MRR@10", "NDCG@10"]
    x = np.arange(len(labels))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.2, 5.0), dpi=220)
    fig.patch.set_facecolor("#F5F5F2")

    specs = [
        ("bm25", "#64748B", f"CSR BM25 ({r['bm25']['p50_latency_ms']} ms)"),
        ("tfidf", "#D97706", f"TF-IDF 1-2g ({r['tfidf']['p50_latency_ms']} ms)"),
        ("weighted_rrf", "#2563EB", f"Weighted RRF ({r['weighted_rrf']['p50_latency_ms']} ms)"),
        ("reranked", "#15803D", f"2-Stage Reranker ({r['reranked']['p50_latency_ms']} ms)"),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (key, col, lbl), off in zip(specs, offsets):
        bars = ax.bar(x + off, [r[key][m] * 100 for m in metrics], width=w, color=col, label=lbl, edgecolor="#14161A", lw=0.35)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=7.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 106)
    ax.set_title(
        f"RAGCheck V2 Scaled Benchmark — {report['num_eval_queries']:,} Held-Out Queries over {report['num_passages']:,} Passages",
        fontsize=11.5,
        pad=12,
    )
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E5E5E0", fontsize=8.8)
    ax.grid(True, axis="y")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
