from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Passage:
    doc_id: int
    title: str
    text: str


@dataclass
class RetrievedChunk:
    doc_id: int
    title: str
    text: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


class HybridRetriever:
    """Three-mode retriever over a document corpus:
    - 'bm25': Okapi BM25 lexical inverted-index search
    - 'dense': L2-normalized TF-IDF + TruncatedSVD(128) dense vector cosine search
    - 'hybrid': Reciprocal Rank Fusion (RRF, k=60) combining BM25 and Dense rankings
    """

    def __init__(self, passages: list[Passage], svd_dim: int = 128, k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = passages
        self.k1 = k1
        self.b = b
        self._n = len(passages)

        # Build BM25 inverted index
        self._doc_lens = np.zeros(self._n, dtype=np.float64)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        df_counts: Counter[str] = Counter()

        for i, p in enumerate(passages):
            toks = tokenize(f"{p.title} {p.text}")
            self._doc_lens[i] = len(toks)
            tf = Counter(toks)
            for term, freq in tf.items():
                self._postings.setdefault(term, []).append((i, freq))
                df_counts[term] += 1

        self._avgdl = float(np.mean(self._doc_lens)) if self._n > 0 else 1.0
        self._idf: dict[str, float] = {
            t: math.log((self._n - df + 0.5) / (df + 0.5) + 1.0) for t, df in df_counts.items()
        }

        # Build Dense SVD semantic index
        corpus_texts = [f"{p.title} {p.text}" for p in passages]
        min_df = 2 if self._n >= 20 else 1
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_features=20000, sublinear_tf=True)
        X_sparse = self._tfidf.fit_transform(corpus_texts)
        n_comp = max(2, min(svd_dim, X_sparse.shape[1] - 1, self._n - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self._dense_mat = normalize(self._svd.fit_transform(X_sparse), norm="l2").astype(np.float32)

    def _bm25_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self._n, dtype=np.float64)
        for term in tokenize(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for doc_idx, tf in postings:
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def _dense_scores(self, query: str) -> np.ndarray:
        q_vec = self._svd.transform(self._tfidf.transform([query]))
        q_norm = normalize(q_vec, norm="l2").astype(np.float32)[0]
        return self._dense_mat @ q_norm

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        bm25_s = self._bm25_scores(query)
        dense_s = self._dense_scores(query)

        if mode == "bm25":
            order = np.argsort(-bm25_s)[:top_k]
            return [
                RetrievedChunk(
                    doc_id=self.passages[i].doc_id,
                    title=self.passages[i].title,
                    text=self.passages[i].text,
                    score=round(float(bm25_s[i]), 4),
                    bm25_rank=rank + 1,
                )
                for rank, i in enumerate(order)
            ]

        if mode == "dense":
            order = np.argsort(-dense_s)[:top_k]
            return [
                RetrievedChunk(
                    doc_id=self.passages[i].doc_id,
                    title=self.passages[i].title,
                    text=self.passages[i].text,
                    score=round(float(dense_s[i]), 4),
                    dense_rank=rank + 1,
                )
                for rank, i in enumerate(order)
            ]

        # Hybrid Reciprocal Rank Fusion over top-40 candidates from each retriever
        pool = min(40, self._n)
        bm25_top = np.argsort(-bm25_s)[:pool]
        dense_top = np.argsort(-dense_s)[:pool]

        bm25_ranks = {int(doc_i): r + 1 for r, doc_i in enumerate(bm25_top)}
        dense_ranks = {int(doc_i): r + 1 for r, doc_i in enumerate(dense_top)}
        candidates = set(bm25_ranks) | set(dense_ranks)

        fused: list[tuple[int, float]] = []
        for doc_i in candidates:
            score = 0.0
            if doc_i in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[doc_i])
            if doc_i in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[doc_i])
            fused.append((doc_i, score))

        fused.sort(key=lambda kv: -kv[1])
        return [
            RetrievedChunk(
                doc_id=self.passages[doc_i].doc_id,
                title=self.passages[doc_i].title,
                text=self.passages[doc_i].text,
                score=round(score, 5),
                bm25_rank=bm25_ranks.get(doc_i),
                dense_rank=dense_ranks.get(doc_i),
            )
            for doc_i, score in fused[:top_k]
        ]
