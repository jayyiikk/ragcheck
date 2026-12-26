from __future__ import annotations

import re
from dataclasses import dataclass

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "from", "as", "that",
    "this", "these", "those", "it", "its", "and", "or", "but", "if", "then",
    "so", "than", "into", "over", "under", "about", "between", "through",
    "during", "before", "after", "has", "have", "had", "do", "does", "did",
    "can", "could", "would", "should", "will", "may", "might", "not", "no",
}

ABSTAIN_RE = re.compile(
    r"\b(not found in|not mentioned|cannot be answered|cannot answer|does not provide|does not contain|no information|insufficient context|unanswerable|not stated|not specified)\b",
    re.IGNORECASE,
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
TOKEN_RE = re.compile(r"[a-z0-9]+")
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
NEGATION_RE = re.compile(r"\b(not|never|no|none|neither|nor|cannot|can't|didn't|doesn't|wasn't|weren't|isn't|aren't|without)\b", re.IGNORECASE)


@dataclass
class ClaimAudit:
    claim: str
    supported: bool
    support_score: float
    ungrounded_numbers: list[str]
    reason: str


@dataclass
class FaithfulnessReport:
    abstained: bool
    faithfulness_score: float
    total_claims: int
    supported_claims: int
    hallucinated_claims: int
    claims: list[ClaimAudit]


def _content_tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1}


def is_abstention(answer: str) -> bool:
    return bool(ABSTAIN_RE.search(answer.strip())) or len(answer.strip()) == 0


def audit_faithfulness(answer: str, context_chunks: list[str], support_threshold: float = 0.45) -> FaithfulnessReport:
    """Verify each atomic sentence/claim in an LLM answer against retrieved context chunks.
    Flags claims that introduce ungrounded numbers/years or lack lexical grounding support.
    """
    cleaned = answer.strip()
    if is_abstention(cleaned):
        return FaithfulnessReport(
            abstained=True,
            faithfulness_score=1.0,
            total_claims=0,
            supported_claims=0,
            hallucinated_claims=0,
            claims=[],
        )

    joined_ctx = " ".join(context_chunks)
    ctx_tokens = _content_tokens(joined_ctx)
    ctx_nums = set(NUM_RE.findall(joined_ctx))
    ctx_sents = [s.strip() for chunk in context_chunks for s in SENT_SPLIT_RE.split(chunk) if len(s.strip()) >= 4]

    raw_sents = [s.strip() for s in SENT_SPLIT_RE.split(cleaned) if len(s.strip()) >= 4]
    if not raw_sents:
        raw_sents = [cleaned]

    audits: list[ClaimAudit] = []
    for sent in raw_sents:
        c_toks = _content_tokens(sent)
        c_nums = set(NUM_RE.findall(sent))
        ungrounded_nums = sorted(c_nums - ctx_nums)

        if not c_toks:
            score = 1.0 if not ungrounded_nums else 0.0
        else:
            score = len(c_toks & ctx_tokens) / len(c_toks)

        # Check negation polarity against best-matching context sentence
        negation_mismatch = False
        if ctx_sents and c_toks:
            best_ctx = max(ctx_sents, key=lambda cs: len(_content_tokens(cs) & c_toks))
            overlap_ratio = len(_content_tokens(best_ctx) & c_toks) / max(len(c_toks), 1)
            if overlap_ratio >= 0.45:
                claim_neg = bool(NEGATION_RE.search(sent))
                ctx_neg = bool(NEGATION_RE.search(best_ctx))
                if claim_neg != ctx_neg:
                    negation_mismatch = True

        supported = (score >= support_threshold) and (len(ungrounded_nums) == 0) and (not negation_mismatch)
        if ungrounded_nums:
            reason = f"Introduces ungrounded numeric value(s): {', '.join(ungrounded_nums)}"
        elif negation_mismatch:
            reason = "Negation polarity mismatch against best-matching context sentence"
        elif not supported:
            reason = f"Low context grounding overlap ({score:.0%} < {support_threshold:.0%})"
        else:
            reason = f"Grounded in retrieved passages ({score:.0%} lexical support)"

        audits.append(
            ClaimAudit(
                claim=sent,
                supported=supported,
                support_score=round(score, 3),
                ungrounded_numbers=ungrounded_nums,
                reason=reason,
            )
        )

    n_sup = sum(1 for a in audits if a.supported)
    return FaithfulnessReport(
        abstained=False,
        faithfulness_score=round(n_sup / max(len(audits), 1), 4),
        total_claims=len(audits),
        supported_claims=n_sup,
        hallucinated_claims=len(audits) - n_sup,
        claims=audits,
    )


def squad_token_f1(prediction: str, gold_answers: list[str]) -> float:
    """Standard SQuAD token-level F1 score against reference answer strings."""
    if not gold_answers:
        return 1.0 if is_abstention(prediction) else 0.0
    pred_toks = TOKEN_RE.findall(prediction.lower())
    if not pred_toks:
        return 0.0
    best = 0.0
    for gold in gold_answers:
        gold_toks = TOKEN_RE.findall(gold.lower())
        if not gold_toks:
            continue
        common = sum(min(pred_toks.count(t), gold_toks.count(t)) for t in set(pred_toks) & set(gold_toks))
        if common == 0:
            continue
        prec = common / len(pred_toks)
        rec = common / len(gold_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return round(best, 4)


def squad_span_containment(prediction: str, gold_answers: list[str]) -> float:
    """1.0 if any normalized gold answer span appears inside a full-sentence LLM prediction."""
    if not gold_answers:
        return 1.0 if is_abstention(prediction) else 0.0
    pred_norm = " ".join(TOKEN_RE.findall(prediction.lower()))
    for gold in gold_answers:
        gold_norm = " ".join(TOKEN_RE.findall(gold.lower()))
        if gold_norm and gold_norm in pred_norm:
            return 1.0
    return 0.0
