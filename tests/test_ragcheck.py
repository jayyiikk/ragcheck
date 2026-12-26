from __future__ import annotations

from starlette.testclient import TestClient

from ragcheck.api.app import create_app
from ragcheck.eval.faithfulness import audit_faithfulness, is_abstention, squad_token_f1
from ragcheck.retrieval.hybrid import HybridRetriever, Passage


def test_hybrid_rrf_retriever_ranks_relevant_passage_first():
    passages = [
        Passage(0, "PostgreSQL", "PostgreSQL uses port 5432 by default and supports MVCC snapshot isolation."),
        Passage(1, "Redis", "Redis is an in-memory key-value store running on default port 6379."),
        Passage(2, "Kafka", "Apache Kafka stores partitioned event logs with configurable retention."),
        Passage(3, "DuckDB", "DuckDB is an in-process columnar OLAP SQL engine optimized for Parquet."),
    ]
    ret = HybridRetriever(passages, svd_dim=3)
    for mode in ("bm25", "dense", "hybrid"):
        hits = ret.search("Which port does PostgreSQL use by default?", top_k=2, mode=mode)
        assert hits[0].doc_id == 0


def test_faithfulness_auditor_flags_ungrounded_numbers_and_hallucinations():
    ctx = ["The Eiffel Tower in Paris was completed in 1889 and stands 330 meters tall."]
    good = audit_faithfulness("The Eiffel Tower in Paris was completed in 1889.", ctx)
    assert good.faithfulness_score == 1.0
    assert good.hallucinated_claims == 0

    bad = audit_faithfulness("The Eiffel Tower was completed in 1924 and costs 500 million euros.", ctx)
    assert bad.hallucinated_claims == 1
    assert "1924" in bad.claims[0].ungrounded_numbers

    # Negation polarity flip must be caught as hallucination
    neg_flip = audit_faithfulness("The Eiffel Tower in Paris was not completed in 1889.", ctx)
    assert neg_flip.hallucinated_claims == 1
    assert "Negation" in neg_flip.claims[0].reason

    from ragcheck.eval.faithfulness import squad_span_containment

    assert squad_span_containment("The Eiffel Tower was completed in 1889.", ["1889"]) == 1.0

    abstain = audit_faithfulness("Not found in context.", ctx)
    assert abstain.abstained is True
    assert is_abstention("Not found in context.") is True
    assert squad_token_f1("1889", ["1889"]) == 1.0


def test_ragcheck_api_search_and_ask_endpoints():
    passages = [
        Passage(0, "HTTP", "HTTP 429 indicates Too Many Requests for rate limiting."),
        Passage(1, "DNS", "DNS resolves domain names to IP addresses."),
        Passage(2, "TLS", "TLS encrypts HTTP traffic over HTTPS connections."),
    ]
    app = create_app(passages_override=passages, ollama_url="http://127.0.0.1:19999")
    with TestClient(app) as client:
        assert client.get("/api/health").json()["passages"] == 3
        s = client.post("/api/search", json={"query": "rate limiting status code", "mode": "reranked", "top_k": 2})
        assert s.status_code == 200
        assert s.json()["chunks"][0]["doc_id"] == 0
        assert client.post("/api/search", json={"query": "rate limiting", "top_k": "bad"}).status_code == 400

        a = client.post("/api/ask", json={"query": "What is HTTP 429?", "mode": "reranked", "grounded": True})
        assert a.status_code == 200
        assert "faithfulness" in a.json()

        cmp_res = client.post("/api/compare", json={"query": "What is HTTP 429?", "mode": "reranked"})
        assert cmp_res.status_code == 200
        assert "naive" in cmp_res.json() and "grounded" in cmp_res.json()

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "ragcheck_queries_total 3" in prom.text


def test_scaled_csr_engine_and_stage2_reranker():
    from ragcheck.retrieval.scaled_engine import ScaledRetrievalEngine

    passages = [
        Passage(0, "PostgreSQL", "PostgreSQL uses port 5432 by default and supports MVCC."),
        Passage(1, "Redis", "Redis runs on port 6379 for in-memory key-value caching."),
        Passage(2, "Kafka", "Apache Kafka partitions streaming events by key."),
        Passage(3, "DuckDB", "DuckDB executes vectorized OLAP SQL queries over Parquet."),
    ]
    eng = ScaledRetrievalEngine(passages)
    eng.fit_reranker([("default port for PostgreSQL", 0), ("in-memory cache port 6379", 1)])
    for mode in ("bm25", "tfidf", "weighted_rrf", "reranked"):
        ids = eng.retrieve_ids("Which port does PostgreSQL use by default?", top_k=2, mode=mode)
        assert ids[0] == 0
