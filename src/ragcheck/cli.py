from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ragcheck.benchmarks.squad_bench import run_live_ollama_hallucination_eval, run_retrieval_benchmark
from ragcheck.retrieval.scaled_engine import run_20k_scaled_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ragcheck",
        description="Hybrid BM25+Dense RRF retrieval and claim-level hallucination faithfulness engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ret = sub.add_parser("bench-retrieval", help="Run 2,000-query SQuAD v2 retrieval benchmark (BM25 vs Dense vs RRF)")
    ret.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ret.add_argument("--report-out", type=Path, default=Path("data/retrieval_report.json"))
    ret.add_argument("--fig-out", type=Path, default=Path("docs/figures/01_retrieval_benchmark.png"))
    ret.add_argument("--queries", type=int, default=2000)

    b20 = sub.add_parser("bench-20k", help="Run 5,000-query benchmark over 20,233 combined SQuAD v2 passages")
    b20.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    b20.add_argument("--report-out", type=Path, default=Path("data/scaled_20k_report.json"))
    b20.add_argument("--fig-out", type=Path, default=Path("docs/figures/03_scaled_20k_reranker_benchmark.png"))
    b20.add_argument("--queries", type=int, default=5000)

    gate = sub.add_parser("ci-gate", help="Automated CI regression gate checking retrieval & faithfulness SLAs")
    gate.add_argument("--retrieval-report", type=Path, default=Path("data/scaled_20k_report.json"))
    gate.add_argument("--min-recall5", type=float, default=0.75)
    gate.add_argument("--min-mrr10", type=float, default=0.65)

    hall = sub.add_parser("bench-ollama", help="Run live local Ollama hallucination & faithfulness eval on SQuAD v2")
    hall.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    hall.add_argument("--report-out", type=Path, default=Path("data/ollama_hallucination_report.json"))
    hall.add_argument("--fig-out", type=Path, default=Path("docs/figures/02_live_hallucination_eval.png"))
    hall.add_argument("--model", default="llama3.2:1b")
    hall.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    hall.add_argument("--n-each", type=int, default=20)

    serve = sub.add_parser("serve", help="Start the RAGCheck API and calm React 19 Workbench")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8060)
    serve.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    serve.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    serve.add_argument("--model", default="llama3.2:1b")

    args = parser.parse_args(argv)

    if args.command == "bench-retrieval":
        rep = run_retrieval_benchmark(args.raw_dir, args.report_out, args.fig_out, n_queries=args.queries)
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "bench-20k":
        rep = run_20k_scaled_benchmark(args.raw_dir, args.report_out, args.fig_out, n_eval_queries=args.queries)
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "ci-gate":
        rep = json.loads(args.retrieval_report.read_text(encoding="utf-8"))
        best = rep["retrievers"].get("reranked") or rep["retrievers"]["bm25"]
        r5 = float(best["recall_at_5"])
        mrr = float(best["mrr_at_10"])
        ok = (r5 >= args.min_recall5) and (mrr >= args.min_mrr10)
        print(f"RAG CI Gate: {'PASS' if ok else 'FAIL'} | Recall@5={r5:.4f} (min {args.min_recall5}) | MRR@10={mrr:.4f} (min {args.min_mrr10})")
        return 0 if ok else 1

    if args.command == "bench-ollama":
        rep = run_live_ollama_hallucination_eval(
            args.raw_dir,
            args.report_out,
            args.fig_out,
            model=args.model,
            base_url=args.ollama_url,
            n_each=args.n_each,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.command == "serve":
        import uvicorn

        from ragcheck.api.app import create_app

        app = create_app(raw_dir=args.raw_dir, ollama_url=args.ollama_url, ollama_model=args.model)
        print(f"RAGCheck Workbench running at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
