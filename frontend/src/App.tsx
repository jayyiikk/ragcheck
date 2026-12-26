import { useEffect, useState } from "react";
import { CheckCircle2, FileSearch, Play, ShieldAlert, Sparkles } from "lucide-react";

interface RetrievedChunk {
  doc_id: number;
  title: string;
  text: string;
  score: number;
  bm25_rank?: number | null;
  dense_rank?: number | null;
}

interface ClaimAudit {
  claim: string;
  supported: boolean;
  support_score: number;
  ungrounded_numbers: string[];
  reason: string;
}

interface AskResponse {
  query: string;
  mode: string;
  grounded_prompt: boolean;
  llm_source: string;
  retrieval_ms: number;
  llm_ms: number;
  raw_answer: string;
  final_answer: string;
  gated_to_abstain: boolean;
  abstained: boolean;
  faithfulness: {
    abstained: boolean;
    faithfulness_score: number;
    total_claims: number;
    supported_claims: number;
    hallucinated_claims: number;
    claims: ClaimAudit[];
  };
  chunks: RetrievedChunk[];
}

interface SampleQ {
  question: string;
  answerable: boolean;
  title: string;
}

export default function App() {
  const [query, setQuery] = useState("In what country is Normandy located?");
  const [mode, setMode] = useState<"reranked" | "bm25" | "weighted_rrf" | "tfidf">("reranked");
  const [grounded, setGrounded] = useState(true);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<AskResponse | null>(null);
  const [samples, setSamples] = useState<SampleQ[]>([]);
  const [bench, setBench] = useState<Record<string, any>>({});
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/samples")
      .then((r) => r.json())
      .then((d) => setSamples(d.samples ?? []))
      .catch(() => {});
    fetch("/api/benchmarks")
      .then((r) => r.json())
      .then((d) => setBench(d ?? {}))
      .catch(() => {});
  }, []);

  const runAsk = async (qOverride?: string) => {
    const q = (qOverride ?? query).trim();
    if (!q) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, mode, grounded }),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || "Request failed");
      } else {
        setResult(data);
      }
    } catch {
      setError("Unable to reach RAGCheck backend");
    } finally {
      setLoading(false);
    }
  };

  const s20 = bench.scaled_20k?.retrievers;
  const retMetrics = s20 ?? bench.retrieval?.retrievers;
  const ollMetrics = bench.ollama;

  return (
    <div className="min-h-screen bg-[#f5f5f2] text-[#14161a]">
      {/* Calm Charcoal Header */}
      <header className="sticky top-0 z-30 border-b border-neutral-800 bg-[#14161a] text-white">
        <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-4 px-6 py-3.5">
          <div className="flex items-center gap-3">
            <span className="font-display text-lg font-extrabold tracking-tight">
              RAGCHECK<span className="text-[#d9381e]">.</span>
            </span>
            <span className="rounded-full border border-neutral-800 bg-neutral-900 px-3 py-0.5 font-mono text-[11px] text-neutral-300">
              SQuAD v2 · 1,204 Passages · Live Ollama
            </span>
          </div>
          <div className="flex items-center gap-3 text-xs text-neutral-400">
            <span>BM25 + Dense SVD + Reciprocal Rank Fusion</span>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-[1360px] space-y-5 px-6 py-6">
        {/* Summary Benchmark Strip */}
        <div className="grid grid-cols-2 gap-3.5 lg:grid-cols-4">
          <div className="rounded-3xl bg-[#14161a] p-5 text-white">
            <div className="font-mono text-[11px] text-neutral-400">
              {s20 ? "2-Stage Reranker Recall@5 (20k)" : "Hybrid RRF Recall@5"}
            </div>
            <div className="mt-2 font-display text-3xl font-extrabold tabular-nums">
              {retMetrics ? `${((s20 ? s20.reranked.recall_at_5 : retMetrics.hybrid.recall_at_5) * 100).toFixed(1)}%` : "—"}
            </div>
            <div className="mt-1 font-mono text-[11px] text-neutral-400">
              vs CSR BM25 {retMetrics ? `${(retMetrics.bm25.recall_at_5 * 100).toFixed(1)}%` : "—"} ·{" "}
              {s20 ? `R@1 ${(s20.reranked.recall_at_1 * 100).toFixed(1)}%` : ""}
            </div>
          </div>

          <div className="rounded-3xl border border-neutral-200/90 bg-white p-5">
            <div className="font-mono text-[11px] text-neutral-500">
              {s20 ? "2-Stage Reranker MRR@10" : "Hybrid RRF MRR@10"}
            </div>
            <div className="mt-2 font-display text-3xl font-extrabold tabular-nums text-[#14161a]">
              {retMetrics ? `${((s20 ? s20.reranked.mrr_at_10 : retMetrics.hybrid.mrr_at_10) * 100).toFixed(1)}%` : "—"}
            </div>
            <div className="mt-1 font-mono text-[11px] text-neutral-400">
              p50 {retMetrics ? `${s20 ? s20.reranked.p50_latency_ms : retMetrics.hybrid.p50_latency_ms} ms` : "—"} (
              {s20 ? "n=5,000 queries" : "n=2,000 queries"})
            </div>
          </div>

          <div className="rounded-3xl border border-neutral-200/90 bg-white p-5">
            <div className="font-mono text-[11px] text-neutral-500">Unanswerable Refusal</div>
            <div className="mt-2 font-display text-3xl font-extrabold tabular-nums text-[#14161a]">
              {ollMetrics ? `${(ollMetrics.grounded_rag.gated_refusal_rate * 100).toFixed(0)}%` : "—"}
            </div>
            <div className="mt-1 font-mono text-[11px] text-neutral-400">
              Naive RAG: {ollMetrics ? `${(ollMetrics.naive_rag.unanswerable_refusal_rate * 100).toFixed(0)}%` : "—"}
            </div>
          </div>

          <div className="rounded-3xl border border-neutral-200/90 bg-white p-5">
            <div className="font-mono text-[11px] text-neutral-500">Mean Claim Faithfulness</div>
            <div className="mt-2 font-display text-3xl font-extrabold tabular-nums text-[#14161a]">
              {ollMetrics ? `${(ollMetrics.grounded_rag.mean_claim_faithfulness * 100).toFixed(1)}%` : "—"}
            </div>
            <div className="mt-1 font-mono text-[11px] text-neutral-400">
              Live {ollMetrics?.model ?? "llama3.2:1b"}
            </div>
          </div>
        </div>

        {/* Interactive Query & Control Panel */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            runAsk();
          }}
          className="rounded-3xl border border-neutral-200/90 bg-white p-5"
        >
          <div className="flex flex-wrap items-center gap-3">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask any question over 1,204 SQuAD v2 Wikipedia passages..."
              className="h-10 min-w-[260px] flex-1 rounded-full border border-neutral-300 bg-[#f9f9f7] px-4 text-sm text-[#14161a] focus:border-[#14161a] focus:bg-white focus:outline-none"
            />
            <div className="flex rounded-full border border-neutral-200 bg-neutral-100 p-1 text-xs">
              {(["reranked", "bm25", "weighted_rrf", "tfidf"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setMode(m)}
                  className={`rounded-full px-3 py-1 font-semibold uppercase transition-colors ${
                    mode === m ? "bg-[#14161a] text-white" : "text-neutral-600 hover:text-[#14161a]"
                  }`}
                >
                  {m === "weighted_rrf" ? "RRF" : m}
                </button>
              ))}
            </div>
            <label className="flex cursor-pointer items-center gap-2 rounded-full border border-neutral-200 px-3.5 py-2 text-xs font-semibold text-neutral-700">
              <input
                type="checkbox"
                checked={grounded}
                onChange={(e) => setGrounded(e.target.checked)}
                className="accent-[#14161a]"
              />
              Faithfulness Gate
            </label>
            <button
              type="submit"
              disabled={loading}
              className="inline-flex h-10 items-center gap-2 rounded-full bg-[#d9381e] px-5 text-xs font-bold text-white transition-colors hover:bg-[#be2e17] disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {loading ? "Running..." : "Retrieve & Verify"}
            </button>
          </div>

          {samples.length > 0 && (
            <div className="mt-3.5 flex flex-wrap items-center gap-1.5">
              <span className="mr-1 font-mono text-[11px] text-neutral-400">Try SQuAD v2:</span>
              {samples.slice(0, 6).map((s, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => {
                    setQuery(s.question);
                    runAsk(s.question);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-full border border-neutral-200 bg-[#f9f9f7] px-3 py-1 text-[11px] text-neutral-700 transition-colors hover:border-neutral-400 hover:bg-white"
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${s.answerable ? "bg-emerald-600" : "bg-[#d9381e]"}`}
                  />
                  <span className="max-w-[240px] truncate">{s.question}</span>
                </button>
              ))}
            </div>
          )}
          {error && <p className="mt-3 text-xs font-medium text-[#d9381e]">{error}</p>}
        </form>

        {/* Results Split or Initial Empty State */}
        {!result ? (
          <div className="rounded-3xl border border-dashed border-neutral-300 bg-white/70 p-10 text-center">
            <p className="font-display text-base font-bold text-[#14161a]">Ready to Retrieve &amp; Verify</p>
            <p className="mx-auto mt-1.5 max-w-md text-xs text-neutral-500">
              Click <strong>Retrieve &amp; Verify</strong> above or pick any green (answerable) / red (unanswerable) SQuAD v2 chip to compare 2-stage reranking and live Ollama claim-level faithfulness.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_420px]">
            {/* Left: Retrieved Passages */}
            <div className="space-y-3">
              <div className="flex items-center justify-between px-1">
                <h2 className="flex items-center gap-2 font-display text-sm font-bold text-[#14161a]">
                  <FileSearch className="h-4 w-4 text-neutral-500" />
                  Top Retrieved Passages ({result.mode.toUpperCase()})
                </h2>
                <span className="font-mono text-xs text-neutral-500">
                  Retrieval {result.retrieval_ms} ms · LLM {result.llm_ms} ms ({result.llm_source})
                </span>
              </div>
              {result.chunks.map((c, idx) => (
                <div key={c.doc_id} className="rounded-3xl border border-neutral-200/90 bg-white p-5">
                  <div className="mb-2 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="rounded-full bg-[#14161a] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                        Rank #{idx + 1}
                      </span>
                      <span className="text-xs font-bold text-[#14161a]">{c.title}</span>
                    </div>
                    <div className="flex items-center gap-2 font-mono text-[11px] text-neutral-500">
                      <span>score {c.score}</span>
                      {c.bm25_rank && <span>· BM25 #{c.bm25_rank}</span>}
                      {c.dense_rank && <span>· Dense #{c.dense_rank}</span>}
                    </div>
                  </div>
                  <p className="text-xs leading-relaxed text-neutral-700">{c.text}</p>
                </div>
              ))}
            </div>

            {/* Right: Calm Charcoal Faithfulness Inspector */}
            <aside className="flex flex-col overflow-hidden rounded-3xl bg-[#14161a] p-5 text-neutral-100">
              <div className="flex items-center justify-between border-b border-neutral-800 pb-3.5">
                <span className="flex items-center gap-2 font-display text-sm font-bold text-white">
                  <Sparkles className="h-4 w-4 text-neutral-400" />
                  Answer &amp; Claim Audit
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold ${
                    result.abstained
                      ? "bg-neutral-800 text-neutral-200"
                      : result.faithfulness.hallucinated_claims === 0
                        ? "bg-emerald-500/20 text-emerald-300"
                        : "bg-rose-500/20 text-rose-300"
                  }`}
                >
                  {result.abstained
                    ? "ABSTAINED"
                    : `${(result.faithfulness.faithfulness_score * 100).toFixed(0)}% FAITHFUL`}
                </span>
              </div>

              <div className="mt-4 rounded-2xl border border-neutral-800 bg-neutral-900/70 p-4">
                <div className="font-mono text-[10px] uppercase tracking-wider text-neutral-500">Final Answer</div>
                <p className="mt-1.5 text-sm leading-relaxed text-white">{result.final_answer}</p>
                {result.gated_to_abstain && (
                  <div className="mt-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 p-2.5 font-mono text-[10px] text-amber-200">
                    <div>Gate blocked ungrounded draft:</div>
                    <div className="mt-1 text-neutral-300">&quot;{result.raw_answer}&quot;</div>
                  </div>
                )}
              </div>

              <div className="mt-4 space-y-2.5">
                <div className="font-mono text-[10px] uppercase tracking-wider text-neutral-500">
                  Claim-Level Grounding ({result.faithfulness.supported_claims}/{result.faithfulness.total_claims} supported)
                </div>
                {result.faithfulness.claims.length === 0 ? (
                  <p className="text-xs text-neutral-400">Model abstained cleanly — no ungrounded claims emitted.</p>
                ) : (
                  result.faithfulness.claims.map((cl, i) => (
                    <div key={i} className="rounded-2xl border border-neutral-800 bg-neutral-900/60 p-3 text-xs">
                      <div className="flex items-start gap-2">
                        {cl.supported ? (
                          <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                        ) : (
                          <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
                        )}
                        <div>
                          <p className="text-neutral-200">{cl.claim}</p>
                          <p className="mt-1 font-mono text-[10px] text-neutral-400">{cl.reason}</p>
                        </div>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </aside>
          </div>
        )}
      </div>
    </div>
  );
}
