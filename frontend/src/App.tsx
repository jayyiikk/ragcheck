import { useEffect, useMemo, useState } from "react";
import { BarChart3, CheckCircle2, Columns2, FileSearch, Play, ShieldAlert, Sparkles } from "lucide-react";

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

interface FaithfulnessData {
  abstained: boolean;
  faithfulness_score: number;
  total_claims: number;
  supported_claims: number;
  hallucinated_claims: number;
  claims: ClaimAudit[];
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
  faithfulness: FaithfulnessData;
  chunks: RetrievedChunk[];
}

interface CompareResponse {
  query: string;
  mode: string;
  llm_source: string;
  retrieval_ms: number;
  chunks: RetrievedChunk[];
  naive: {
    llm_ms: number;
    answer: string;
    abstained: boolean;
    faithfulness: FaithfulnessData;
  };
  grounded: {
    llm_ms: number;
    raw_answer: string;
    final_answer: string;
    gated_to_abstain: boolean;
    abstained: boolean;
    faithfulness: FaithfulnessData;
  };
}

interface SampleQ {
  question: string;
  answerable: boolean;
  title: string;
}

const STOP = new Set([
  "what", "when", "where", "which", "who", "how", "does", "did", "was", "were", "the", "and",
  "for", "with", "that", "this", "from", "into", "about", "have", "been", "are", "not",
]);

function extractTerms(text: string): string[] {
  return Array.from(
    new Set(
      text
        .toLowerCase()
        .split(/[^a-z0-9]+/)
        .filter((w) => w.length >= 3 && !STOP.has(w))
    )
  ).slice(0, 12);
}

function HighlightedPassage({ text, terms }: { text: string; terms: string[] }) {
  if (terms.length === 0) return <p className="text-xs leading-relaxed text-neutral-700">{text}</p>;
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`\\b(${escaped.join("|")})\\b`, "gi");
  const parts = text.split(re);
  return (
    <p className="text-xs leading-relaxed text-neutral-700">
      {parts.map((part, idx) =>
        idx % 2 === 1 ? (
          <mark key={idx} className="rounded bg-amber-100/90 px-0.5 font-medium text-[#14161a]">
            {part}
          </mark>
        ) : (
          <span key={idx}>{part}</span>
        )
      )}
    </p>
  );
}

function bestChunkForClaim(claim: string, chunks: RetrievedChunk[]): number {
  const cTerms = new Set(extractTerms(claim));
  let bestIdx = 0;
  let bestScore = -1;
  chunks.forEach((ch, idx) => {
    const pTerms = new Set(extractTerms(ch.text));
    let overlap = 0;
    cTerms.forEach((t) => {
      if (pTerms.has(t)) overlap += 1;
    });
    if (overlap > bestScore) {
      bestScore = overlap;
      bestIdx = idx;
    }
  });
  return bestIdx;
}

export default function App() {
  const [view, setView] = useState<"workbench" | "benchmarks">("workbench");
  const [query, setQuery] = useState("In what country is Normandy located?");
  const [mode, setMode] = useState<"reranked" | "bm25" | "weighted_rrf" | "tfidf">("reranked");
  const [compareMode, setCompareMode] = useState(true);
  const [grounded, setGrounded] = useState(true);
  const [loadingStage, setLoadingStage] = useState<string | null>(null);
  const [singleResult, setSingleResult] = useState<AskResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [focusedClaim, setFocusedClaim] = useState<string | null>(null);
  const [highlightedChunkIdx, setHighlightedChunkIdx] = useState<number | null>(null);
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

  const runQuery = async (qOverride?: string) => {
    const q = (qOverride ?? query).trim();
    if (!q) return;
    setError(null);
    setFocusedClaim(null);
    setHighlightedChunkIdx(null);
    setLoadingStage("1/2 Retrieving top passages via 2-Stage Reranker...");
    const stageTimer = setTimeout(() => {
      setLoadingStage(
        compareMode
          ? "2/2 Running live Ollama Naive vs. Grounded comparison & claim audit..."
          : "2/2 Generating live Ollama answer & auditing claims..."
      );
    }, 180);

    try {
      if (compareMode) {
        const res = await fetch("/api/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: q, mode }),
        });
        const data = await res.json();
        if (!res.ok) {
          setError(data.error || "Comparison failed");
        } else {
          setSingleResult(null);
          setCompareResult(data);
        }
      } else {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: q, mode, grounded }),
        });
        const data = await res.json();
        if (!res.ok) {
          setError(data.error || "Request failed");
        } else {
          setCompareResult(null);
          setSingleResult(data);
        }
      }
    } catch {
      setError("Unable to reach RAGCheck backend");
    } finally {
      clearTimeout(stageTimer);
      setLoadingStage(null);
    }
  };

  const activeChunks = compareResult?.chunks ?? singleResult?.chunks ?? [];
  const highlightTerms = useMemo(
    () => extractTerms(focusedClaim ?? query),
    [focusedClaim, query]
  );

  const s20 = bench.scaled_20k?.retrievers;
  const oll = bench.ollama;
  const answerableSamples = samples.filter((s) => s.answerable).slice(0, 3);
  const trapSamples = samples.filter((s) => !s.answerable).slice(0, 3);

  const handleClaimClick = (claimText: string) => {
    setFocusedClaim(claimText);
    if (activeChunks.length > 0) {
      setHighlightedChunkIdx(bestChunkForClaim(claimText, activeChunks));
    }
  };

  return (
    <div className="min-h-screen bg-[#f5f5f2] text-[#14161a]">
      {/* Calm Charcoal Header + Slim Inline Telemetry Strip */}
      <header className="sticky top-0 z-30 border-b border-neutral-800 bg-[#14161a] text-white">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-4 px-6 py-3">
          <div className="flex items-center gap-5">
            <span className="font-display text-lg font-extrabold tracking-tight">
              RAGCHECK<span className="text-[#d9381e]">.</span>
            </span>
            <nav className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setView("workbench")}
                className={`rounded-full px-3.5 py-1 text-xs font-semibold transition-colors ${
                  view === "workbench" ? "bg-white text-[#14161a]" : "text-neutral-400 hover:text-white"
                }`}
              >
                Live Workbench
              </button>
              <button
                type="button"
                onClick={() => setView("benchmarks")}
                className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1 text-xs font-semibold transition-colors ${
                  view === "benchmarks" ? "bg-white text-[#14161a]" : "text-neutral-400 hover:text-white"
                }`}
              >
                <BarChart3 className="h-3.5 w-3.5" />
                SQuAD v2 Benchmarks
              </button>
            </nav>
          </div>

          {/* Slim Inline Telemetry Strip (no giant 4-card fold bloat) */}
          <div className="hidden items-center divide-x divide-neutral-800 font-mono text-[11px] text-neutral-300 lg:flex">
            <span className="px-3">
              20k Reranker R@5{" "}
              <strong className="text-white">{s20 ? `${(s20.reranked.recall_at_5 * 100).toFixed(1)}%` : "—"}</strong>
            </span>
            <span className="px-3">
              MRR@10{" "}
              <strong className="text-white">{s20 ? `${(s20.reranked.mrr_at_10 * 100).toFixed(1)}%` : "—"}</strong>
            </span>
            <span className="px-3">
              Trap Refusal{" "}
              <strong className="text-emerald-400">
                {oll ? `${(oll.grounded_rag.gated_refusal_rate * 100).toFixed(0)}%` : "—"}
              </strong>{" "}
              <span className="text-neutral-500">
                (vs {oll ? `${(oll.naive_rag.unanswerable_refusal_rate * 100).toFixed(0)}%` : "—"})
              </span>
            </span>
            <a href="/metrics" target="_blank" rel="noreferrer" className="pl-3 text-neutral-400 hover:text-white">
              /metrics →
            </a>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-[1400px] space-y-5 px-6 py-5">
        {view === "workbench" ? (
          <>
            {/* Compact Interactive Query & Mode Panel */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                runQuery();
              }}
              className="rounded-3xl border border-neutral-200/90 bg-white p-5"
            >
              <div className="flex flex-wrap items-center gap-2.5">
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Ask a question over SQuAD v2 Wikipedia passages..."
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
                <button
                  type="button"
                  onClick={() => setCompareMode((c) => !c)}
                  className={`inline-flex h-10 items-center gap-1.5 rounded-full border px-3.5 text-xs font-semibold transition-colors ${
                    compareMode
                      ? "border-[#14161a] bg-[#14161a] text-white"
                      : "border-neutral-300 bg-white text-neutral-700 hover:border-neutral-500"
                  }`}
                >
                  <Columns2 className="h-3.5 w-3.5" />
                  Compare Naive vs. Gated
                </button>
                {!compareMode && (
                  <label className="flex cursor-pointer items-center gap-1.5 rounded-full border border-neutral-200 px-3 py-2 text-xs font-semibold text-neutral-700">
                    <input
                      type="checkbox"
                      checked={grounded}
                      onChange={(e) => setGrounded(e.target.checked)}
                      className="accent-[#14161a]"
                    />
                    Gate ON
                  </label>
                )}
                <button
                  type="submit"
                  disabled={Boolean(loadingStage)}
                  className="inline-flex h-10 items-center gap-1.5 rounded-full bg-[#d9381e] px-5 text-xs font-bold text-white transition-colors hover:bg-[#be2e17] disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  {loadingStage ? "Running..." : compareMode ? "Compare Live" : "Retrieve & Verify"}
                </button>
              </div>

              {/* Clearly Labeled Sample Chips (Answerable vs Unanswerable Hallucination Traps) */}
              {samples.length > 0 && (
                <div className="mt-3.5 flex flex-wrap items-center gap-y-2 gap-x-4 border-t border-neutral-100 pt-3">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-800">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-600" />
                      Answerable
                    </span>
                    {answerableSamples.map((s, idx) => (
                      <button
                        key={`a-${idx}`}
                        type="button"
                        onClick={() => {
                          setQuery(s.question);
                          runQuery(s.question);
                        }}
                        className="max-w-[230px] truncate rounded-full border border-neutral-200 bg-[#f9f9f7] px-3 py-1 text-[11px] text-neutral-700 transition-colors hover:border-emerald-400 hover:bg-white"
                      >
                        {s.question}
                      </button>
                    ))}
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2 py-0.5 font-mono text-[10px] font-semibold text-rose-800">
                      <span className="h-1.5 w-1.5 rounded-full bg-[#d9381e]" />
                      Unanswerable Trap
                    </span>
                    {trapSamples.map((s, idx) => (
                      <button
                        key={`u-${idx}`}
                        type="button"
                        onClick={() => {
                          setQuery(s.question);
                          runQuery(s.question);
                        }}
                        className="max-w-[230px] truncate rounded-full border border-neutral-200 bg-[#f9f9f7] px-3 py-1 text-[11px] text-neutral-700 transition-colors hover:border-rose-400 hover:bg-white"
                      >
                        {s.question}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {error && <p className="mt-3 text-xs font-medium text-[#d9381e]">{error}</p>}
            </form>

            {/* 2-Stage Progress Skeleton During Live Ollama Generation */}
            {loadingStage ? (
              <div className="rounded-3xl border border-neutral-200/90 bg-white p-6">
                <div className="flex items-center gap-2.5 text-xs font-semibold text-[#14161a]">
                  <span className="h-2 w-2 animate-ping rounded-full bg-[#d9381e]" />
                  <span className="font-mono">{loadingStage}</span>
                </div>
                <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
                  <div className="h-40 animate-pulse rounded-2xl bg-neutral-100" />
                  <div className="h-40 animate-pulse rounded-2xl bg-neutral-100" />
                </div>
              </div>
            ) : !compareResult && !singleResult ? (
              <div className="rounded-3xl border border-dashed border-neutral-300 bg-white/75 p-12 text-center">
                <p className="font-display text-base font-bold text-[#14161a]">
                  Compare Naive vs. Faithfulness-Gated RAG Live
                </p>
                <p className="mx-auto mt-1.5 max-w-lg text-xs leading-relaxed text-neutral-500">
                  Click any <strong>Unanswerable Trap</strong> chip above to watch an unguarded 1B LLM hallucinate—and see the Grounded Prompt + Claim Faithfulness Gate catch it side-by-side.
                </p>
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1fr)_500px]">
                {/* Left: Retrieved Passages with Evidence Highlighting */}
                <div className="space-y-3">
                  <div className="flex items-center justify-between px-1">
                    <h2 className="flex items-center gap-2 font-display text-sm font-bold text-[#14161a]">
                      <FileSearch className="h-4 w-4 text-neutral-500" />
                      Retrieved Passages ({(compareResult?.mode ?? singleResult?.mode ?? "").toUpperCase()})
                    </h2>
                    <span className="font-mono text-[11px] text-neutral-500">
                      Retrieval {compareResult?.retrieval_ms ?? singleResult?.retrieval_ms} ms ·{" "}
                      {compareResult?.llm_source ?? singleResult?.llm_source}
                    </span>
                  </div>
                  {activeChunks.map((c, idx) => (
                    <div
                      key={c.doc_id}
                      className={`rounded-3xl border bg-white p-5 transition-all ${
                        highlightedChunkIdx === idx
                          ? "border-[#14161a] ring-2 ring-[#14161a]/10"
                          : "border-neutral-200/90"
                      }`}
                    >
                      <div className="mb-2 flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <span className="rounded-full bg-[#14161a] px-2.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                            Rank #{idx + 1}
                          </span>
                          <span className="text-xs font-bold text-[#14161a]">{c.title}</span>
                          {highlightedChunkIdx === idx && (
                            <span className="rounded-full bg-amber-100 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-900">
                              Matched Claim Source
                            </span>
                          )}
                        </div>
                        <span className="font-mono text-[11px] text-neutral-500">
                          score {c.score}
                          {c.bm25_rank ? ` · BM25 #${c.bm25_rank}` : ""}
                        </span>
                      </div>
                      <HighlightedPassage text={c.text} terms={highlightTerms} />
                    </div>
                  ))}
                </div>

                {/* Right: Side-by-Side Comparison or Single Faithfulness Inspector */}
                <aside className="space-y-3.5">
                  {compareResult ? (
                    <>
                      {/* Card A: Naive Unguarded RAG */}
                      <div className="rounded-3xl border border-neutral-200/90 bg-white p-5">
                        <div className="flex items-center justify-between border-b border-neutral-100 pb-3">
                          <span className="font-display text-xs font-bold uppercase tracking-wide text-neutral-600">
                            Naive Unguarded RAG
                          </span>
                          <span
                            className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-semibold ${
                              compareResult.naive.faithfulness.hallucinated_claims > 0
                                ? "bg-rose-50 text-rose-700"
                                : "bg-emerald-50 text-emerald-700"
                            }`}
                          >
                            {compareResult.naive.abstained
                              ? "ABSTAINED"
                              : `${(compareResult.naive.faithfulness.faithfulness_score * 100).toFixed(0)}% FAITHFUL · ${compareResult.naive.llm_ms} ms`}
                          </span>
                        </div>
                        <p className="mt-3 text-sm leading-relaxed text-[#14161a]">{compareResult.naive.answer}</p>
                        {compareResult.naive.faithfulness.claims.length > 0 && (
                          <div className="mt-3 space-y-1.5">
                            {compareResult.naive.faithfulness.claims.map((cl, i) => (
                              <button
                                key={i}
                                type="button"
                                onClick={() => handleClaimClick(cl.claim)}
                                className="flex w-full items-start gap-2 rounded-xl border border-neutral-200/80 bg-[#f9f9f7] p-2.5 text-left text-xs transition-colors hover:border-neutral-400"
                              >
                                {cl.supported ? (
                                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-600" />
                                ) : (
                                  <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#d9381e]" />
                                )}
                                <div>
                                  <div className="text-neutral-800">{cl.claim}</div>
                                  <div className="mt-0.5 font-mono text-[10px] text-neutral-500">{cl.reason}</div>
                                </div>
                              </button>
                            ))}
                          </div>
                        )}
                      </div>

                      {/* Card B: Grounded + Faithfulness Gate (Charcoal Highlight) */}
                      <div className="rounded-3xl bg-[#14161a] p-5 text-neutral-100">
                        <div className="flex items-center justify-between border-b border-neutral-800 pb-3">
                          <span className="flex items-center gap-1.5 font-display text-xs font-bold uppercase tracking-wide text-white">
                            <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
                            Grounded + Faithfulness Gate
                          </span>
                          <span className="rounded-full bg-emerald-500/20 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                            {compareResult.grounded.abstained
                              ? "SAFE ABSTENTION"
                              : `${(compareResult.grounded.faithfulness.faithfulness_score * 100).toFixed(0)}% FAITHFUL · ${compareResult.grounded.llm_ms} ms`}
                          </span>
                        </div>
                        <p className="mt-3 text-sm leading-relaxed text-white">{compareResult.grounded.final_answer}</p>
                        {compareResult.grounded.gated_to_abstain && (
                          <div className="mt-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 p-2.5 font-mono text-[10px] text-amber-200">
                            Gate blocked ungrounded draft: &quot;{compareResult.grounded.raw_answer}&quot;
                          </div>
                        )}
                        {compareResult.grounded.faithfulness.claims.length > 0 && (
                          <div className="mt-3 space-y-1.5">
                            {compareResult.grounded.faithfulness.claims.map((cl, i) => (
                              <button
                                key={i}
                                type="button"
                                onClick={() => handleClaimClick(cl.claim)}
                                className="flex w-full items-start gap-2 rounded-xl border border-neutral-800 bg-neutral-900/70 p-2.5 text-left text-xs transition-colors hover:border-neutral-600"
                              >
                                {cl.supported ? (
                                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                                ) : (
                                  <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
                                )}
                                <div>
                                  <div className="text-neutral-200">{cl.claim}</div>
                                  <div className="mt-0.5 font-mono text-[10px] text-neutral-400">{cl.reason}</div>
                                </div>
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    </>
                  ) : singleResult ? (
                    <div className="rounded-3xl bg-[#14161a] p-5 text-neutral-100">
                      <div className="flex items-center justify-between border-b border-neutral-800 pb-3">
                        <span className="font-display text-sm font-bold text-white">Answer &amp; Claim Audit</span>
                        <span className="rounded-full bg-emerald-500/20 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                          {singleResult.abstained
                            ? "ABSTAINED"
                            : `${(singleResult.faithfulness.faithfulness_score * 100).toFixed(0)}% FAITHFUL`}
                        </span>
                      </div>
                      <p className="mt-3 text-sm leading-relaxed text-white">{singleResult.final_answer}</p>
                      <div className="mt-3 space-y-1.5">
                        {singleResult.faithfulness.claims.map((cl, i) => (
                          <button
                            key={i}
                            type="button"
                            onClick={() => handleClaimClick(cl.claim)}
                            className="flex w-full items-start gap-2 rounded-xl border border-neutral-800 bg-neutral-900/70 p-2.5 text-left text-xs hover:border-neutral-600"
                          >
                            {cl.supported ? (
                              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                            ) : (
                              <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
                            )}
                            <div>
                              <div className="text-neutral-200">{cl.claim}</div>
                              <div className="mt-0.5 font-mono text-[10px] text-neutral-400">{cl.reason}</div>
                            </div>
                          </button>
                        ))}
                      </div>
                    </div>
                  ) : null}
                </aside>
              </div>
            )}
          </>
        ) : (
          /* Dedicated Clean Benchmarks View */
          <div className="space-y-5">
            <div className="rounded-3xl border border-neutral-200/90 bg-white p-6">
              <h2 className="font-display text-base font-bold text-[#14161a]">
                V2 Scaled Retrieval Benchmark — 5,000 Held-Out Queries over 20,233 Passages
              </h2>
              {s20 ? (
                <table className="mt-4 w-full text-left text-xs">
                  <thead className="border-b border-neutral-200 font-mono text-[11px] text-neutral-500">
                    <tr>
                      <th className="py-2.5">Retriever</th>
                      <th className="py-2.5 text-right">Recall@1</th>
                      <th className="py-2.5 text-right">Recall@5</th>
                      <th className="py-2.5 text-right">MRR@10</th>
                      <th className="py-2.5 text-right">NDCG@10</th>
                      <th className="py-2.5 text-right">p50 Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-neutral-100 font-mono">
                    {(["reranked", "bm25", "weighted_rrf", "tfidf"] as const).map((k) => (
                      <tr key={k} className={k === "reranked" ? "bg-emerald-50/50 font-semibold" : ""}>
                        <td className="py-2.5 font-sans font-semibold text-[#14161a]">{k}</td>
                        <td className="py-2.5 text-right tabular-nums">{(s20[k].recall_at_1 * 100).toFixed(1)}%</td>
                        <td className="py-2.5 text-right tabular-nums">{(s20[k].recall_at_5 * 100).toFixed(1)}%</td>
                        <td className="py-2.5 text-right tabular-nums">{s20[k].mrr_at_10.toFixed(4)}</td>
                        <td className="py-2.5 text-right tabular-nums">{s20[k].ndcg_at_10.toFixed(4)}</td>
                        <td className="py-2.5 text-right tabular-nums">{s20[k].p50_latency_ms} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <p className="mt-3 text-xs text-neutral-500">Run python -m ragcheck.cli bench-20k to populate.</p>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
