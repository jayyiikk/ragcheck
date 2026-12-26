# ragcheck

[![RAGCheck CI](https://github.com/jayyiikk/ragcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/jayyiikk/ragcheck/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A RAG retrieval and claim-level hallucination faithfulness engine benchmarked on **real `rajpurkar/squad_v2` validation passages** (`1,204` Wikipedia passages, `2,000` retrieval queries) and **live local Ollama (`llama3.2:1b`)** generation across answerable and unanswerable questions, with a calm React 19 + TypeScript inspection workbench.

---

## Verified Real-Data Benchmarks (`rajpurkar/squad_v2` + Live Ollama)

### 1. 2,000-Query Retrieval Benchmark (`python -m ragcheck.cli bench-retrieval`)

Evaluated over all **1,204 unique Wikipedia passages** in the `SQuAD v2` validation split:

| Retriever | Recall@1 | Recall@5 | MRR@10 | NDCG@10 | p50 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Okapi BM25** | **`78.6%`** | **`92.9%`** | **`0.8484`** | **`0.8745`** | `12.53 ms` |
| **Hybrid RRF (50/50 BM25 + SVD-128)** | `59.5%` | `84.7%` | `0.7049` | `0.7539` | `11.49 ms` |
| **Dense SVD-128 (TF-IDF + TruncatedSVD)** | `46.4%` | `73.4%` | `0.5787` | `0.6374` | `11.96 ms` |

*Key Engineering Takeaway:* On entity-heavy factual QA like SQuAD v2, exact lexical BM25 outperforms a lightweight 128-dim SVD dense index by +32 points on Recall@1, so naive unweighted 50/50 Reciprocal Rank Fusion degrades BM25 (`92.9% → 84.7%` Recall@5). Hybrid fusion only pays off when paired with a stronger neural bi-encoder or weighted RRF favoring BM25.

![SQuAD v2 2,000-Query Retrieval Benchmark](docs/figures/01_retrieval_benchmark.png)

### 1B. V2 Scaled Benchmark: `5,000` Held-Out Queries over `20,233` Passages (`python -m ragcheck.cli bench-20k`)

Scaled 16.8× by indexing all unique Wikipedia passages from both `SQuAD v2 train + validation` (`20,233` passages, index build `11.3s`), replacing Python BM25 loops with a precomputed `scipy.sparse` CSR matrix multiply (`4.51 ms` p50), and training a 6-feature Stage-2 cross-feature reranker strictly on `1,500` `SQuAD v2 train` queries (zero validation leakage):

| Stage / Retriever (`20,233` Passages, `n = 5,000` Queries) | Recall@1 | Recall@5 | MRR@10 | NDCG@10 | p50 Latency | p95 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **2-Stage Cross-Feature Reranker** | **`71.4%`** | **`85.8%`** | **`0.7765`** | **`0.8052`** | `12.70 ms` | `13.69 ms` |
| Vectorized CSR BM25 | `68.6%` | `85.3%` | `0.7588` | `0.7919` | **`4.51 ms`** | **`5.33 ms`** |
| Weighted RRF (`0.70 BM25 + 0.30 TF-IDF`) | `64.9%` | `82.7%` | `0.7261` | `0.7622` | `12.28 ms` | `13.17 ms` |
| Sparse TF-IDF (1–2gram) | `53.4%` | `73.4%` | `0.6212` | `0.6654` | `11.75 ms` | `13.13 ms` |

- **Automated CI Gate (`python -m ragcheck.cli ci-gate`):** `PASS` (`Recall@5 = 0.8582 >= 0.75`, `MRR@10 = 0.7765 >= 0.65`).
- **Docker Compose Stack:** Multi-stage `Dockerfile` + `docker-compose.yml` (RAGCheck + Ollama).

![RAGCheck V2 20,233-Passage Scaled Benchmark](docs/figures/03_scaled_20k_reranker_benchmark.png)

### 2. Live Local Ollama (`llama3.2:1b`) Hallucination & Faithfulness Eval (`python -m ragcheck.cli bench-ollama`)

Evaluated live against a local Ollama daemon on **40 real `SQuAD v2` questions** (`20` answerable + `20` unanswerable, `p50 = 668.7 ms`):

| Pipeline Mode | Unanswerable Refusal Rate | Mean Claim Faithfulness | Answerable Token-F1 |
| :--- | ---: | ---: | ---: |
| Naive Unguarded RAG | `10.0%` (`2/20`) | `79.1%` | `16.4%` |
| **Grounded Prompt + Faithfulness Gate** | **`80.0%` (`16/20`)** | **`100.0%`** | `12.5%` |

*Key Takeaway:* Without explicit grounding instructions and claim-level verification, `llama3.2:1b` hallucinated on **90% of unanswerable SQuAD v2 questions**. Grounding + claim verification increased correct refusal **8× (`10% → 80%`)** and raised mean claim faithfulness to **`100.0%`**, at the cost of a small drop in answerable Token-F1 (`16.4% → 12.5%`, where full-sentence LLM replies are penalized against short SQuAD span answers).

> **Known Limitation of Lexical Faithfulness Checks:** `audit_faithfulness` combines content-token overlap, ungrounded-number checks, and explicit negation-polarity mismatch detection. While fast and zero-GPU, subtle synonym paraphrases or multi-clause discourse contradictions still require a neural NLI cross-encoder (e.g., `DeBERTa-v3-mnli`) in high-stakes deployments.

![Live Ollama Hallucination and Faithfulness Evaluation](docs/figures/02_live_hallucination_eval.png)

---

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v

# Reproduce the 2,000-query retrieval benchmark & chart
python -m ragcheck.cli bench-retrieval --queries 2000

# Reproduce the live local Ollama hallucination benchmark (requires local Ollama + llama3.2:1b)
python -m ragcheck.cli bench-ollama --model llama3.2:1b --n-each 20

# Build the React 19 UI and start the local workbench on port 8060
cd frontend && npm install && npm run build && cd ..
python -m ragcheck.cli serve --port 8060
```

Open **http://127.0.0.1:8060** to compare BM25, Dense, and Hybrid RRF passages and inspect claim-level faithfulness live.

## License

MIT
