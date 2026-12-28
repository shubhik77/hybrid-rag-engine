"""Post-generation citation faithfulness verifier and low-confidence abstention guardrail."""

from __future__ import annotations

import re
from typing import Optional

from hybrid_rag.models import (
    CitationRef,
    ClaimVerification,
    RetrievalCandidate,
    VerificationReport,
)
from hybrid_rag.retrieval.tokenizer import tokenize
from hybrid_rag.retrieval.vector_store import (
    BaseEmbedder,
    HashProjectionEmbedder,
    cosine_similarity,
)

# Matches inline citations like [incident_response_runbook:2] or [doc-1:0]
CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-/]+:\d+)\]")
# Matches standalone numbers, percentages, durations, or SLA numbers for hallucination checks
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
# Splits sentences while keeping trailing citation brackets attached to the preceding sentence
_CLAIM_SPLIT_RE = re.compile(
    r"(?<=[.!?])(?:\s*(?:\[[A-Za-z0-9_.\-/]+:\d+\]))+\s+|(?<=[.!?])\s+(?=[A-Z0-9])"
)


class CitationVerifier:
    """Verifies atomic claims against cited retrieved chunks and enforces refusal guardrails."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        min_claim_entailment: float = 0.35,
        min_confidence_threshold: float = 0.20,
    ) -> None:
        self.embedder = embedder or HashProjectionEmbedder(dim=256)
        self.min_claim_entailment = min_claim_entailment
        self.min_confidence_threshold = min_confidence_threshold

    def should_abstain(
        self,
        candidates: list[RetrievalCandidate],
        min_confidence: Optional[float] = None,
    ) -> tuple[bool, Optional[str]]:
        """Check whether retrieval confidence is too low to generate a trustworthy answer."""
        threshold = self.min_confidence_threshold if min_confidence is None else min_confidence
        if not candidates:
            return True, "No matching chunks were retrieved from the collection."
        top_score = max(c.rerank_score for c in candidates)
        if top_score < threshold:
            return (
                True,
                f"Top retrieval confidence ({top_score:.3f}) is below threshold ({threshold:.3f}).",
            )
        return False, None

    @staticmethod
    def split_claims(answer: str) -> list[str]:
        """Split an answer into atomic factual claims preserving inline citations."""
        cleaned = answer.strip()
        if not cleaned:
            return []

        claims: list[str] = []
        for line in cleaned.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            stripped = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", stripped)
            # Split at citation boundaries when a sentence ends with ". [doc:0] Next sentence..."
            chunks = re.split(
                r"(?<=\])\s+(?=[A-Z0-9])",
                stripped,
            )
            for chunk in chunks:
                # Further split multi-sentence uncited blocks
                if not CITATION_RE.search(chunk):
                    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", chunk)
                else:
                    parts = [chunk]
                for part in parts:
                    candidate = part.strip()
                    if candidate:
                        claims.append(candidate)
        return claims

    def verify(
        self,
        answer: str,
        candidates: list[RetrievalCandidate],
        *,
        abstained: bool = False,
        abstention_reason: Optional[str] = None,
    ) -> VerificationReport:
        """Audit every claim in ``answer`` against retrieved chunk evidence."""
        if abstained:
            return VerificationReport(
                grounding_score=1.0,
                total_claims=0,
                supported_claims=0,
                unsupported_claims=0,
                invalid_citations=[],
                abstained=True,
                abstention_reason=abstention_reason or "Abstained due to low retrieval confidence.",
                claims=[],
            )

        retrieved_map = {c.chunk.chunk_id: c for c in candidates}
        claims = self.split_claims(answer)
        if not claims:
            return VerificationReport(
                grounding_score=0.0,
                total_claims=0,
                supported_claims=0,
                unsupported_claims=0,
                invalid_citations=[],
                abstained=False,
                claims=[],
            )

        verifications: list[ClaimVerification] = []
        all_invalid: list[str] = []
        supported_count = 0

        for claim_text in claims:
            cited_keys = list(dict.fromkeys(CITATION_RE.findall(claim_text)))
            valid_keys = [k for k in cited_keys if k in retrieved_map]
            invalid_keys = [k for k in cited_keys if k not in retrieved_map]
            for inv in invalid_keys:
                if inv not in all_invalid:
                    all_invalid.append(inv)

            bare_claim = CITATION_RE.sub("", claim_text).strip()

            if not cited_keys:
                verifications.append(
                    ClaimVerification(
                        claim_text=claim_text,
                        cited_keys=[],
                        valid_citations=[],
                        invalid_citations=[],
                        entailment_score=0.0,
                        supported=False,
                        status="uncited",
                        reason="Claim does not include an inline [doc_id:chunk_idx] citation.",
                    )
                )
                continue

            if invalid_keys and not valid_keys:
                verifications.append(
                    ClaimVerification(
                        claim_text=claim_text,
                        cited_keys=cited_keys,
                        valid_citations=[],
                        invalid_citations=invalid_keys,
                        entailment_score=0.0,
                        supported=False,
                        status="invalid_citation",
                        reason=f"Citation(s) {invalid_keys} not found in retrieved context.",
                    )
                )
                continue

            cited_text = " ".join(retrieved_map[k].chunk.text for k in valid_keys)
            entailment, detail = self._compute_entailment(bare_claim, cited_text)

            if invalid_keys:
                # Penalize mixed valid + hallucinated citations
                verifications.append(
                    ClaimVerification(
                        claim_text=claim_text,
                        cited_keys=cited_keys,
                        valid_citations=valid_keys,
                        invalid_citations=invalid_keys,
                        entailment_score=round(entailment * 0.5, 4),
                        supported=False,
                        status="invalid_citation",
                        reason=f"Contains invalid citation(s): {invalid_keys}.",
                    )
                )
                continue

            is_supported = entailment >= self.min_claim_entailment
            if is_supported:
                supported_count += 1
            verifications.append(
                ClaimVerification(
                    claim_text=claim_text,
                    cited_keys=cited_keys,
                    valid_citations=valid_keys,
                    invalid_citations=[],
                    entailment_score=round(entailment, 4),
                    supported=is_supported,
                    status="supported" if is_supported else "unsupported",
                    reason=detail,
                )
            )

        total = len(verifications)
        grounding_score = round(supported_count / total, 4) if total > 0 else 0.0

        return VerificationReport(
            grounding_score=grounding_score,
            total_claims=total,
            supported_claims=supported_count,
            unsupported_claims=total - supported_count,
            invalid_citations=all_invalid,
            abstained=False,
            abstention_reason=None,
            claims=verifications,
        )

    def _compute_entailment(self, claim: str, source_text: str) -> tuple[float, str]:
        """Estimate claim entailment against cited source text using lexical, numeric, and vector signals."""
        claim_tokens = tokenize(claim, remove_stopwords=True, include_subtokens=True)
        source_tokens = set(tokenize(source_text, remove_stopwords=True, include_subtokens=True))

        if not claim_tokens:
            return 0.0, "Claim contains no verifiable content tokens."

        unique_claim = set(claim_tokens)
        matched = unique_claim & source_tokens
        token_recall = len(matched) / len(unique_claim)

        claim_vec = self.embedder.embed_query(claim)
        source_vec = self.embedder.embed_query(source_text)
        dense_sim = max(0.0, cosine_similarity(claim_vec, source_vec))

        score = 0.70 * token_recall + 0.30 * dense_sim

        # Strict numeric/metric verification: catch hallucinated numbers/SLAs/durations
        claim_numbers = set(_NUMBER_RE.findall(claim))
        if claim_numbers:
            source_numbers = set(_NUMBER_RE.findall(source_text))
            missing_numbers = claim_numbers - source_numbers
            if missing_numbers:
                score *= 0.30
                return (
                    score,
                    f"Unsupported numeric value(s) {sorted(missing_numbers)} not present in cited chunk(s).",
                )

        if score >= self.min_claim_entailment:
            return (
                score,
                f"Supported (token_recall={token_recall:.2f}, semantic_sim={dense_sim:.2f}).",
            )
        return (
            score,
            f"Insufficient overlap with cited chunk(s) (token_recall={token_recall:.2f}, semantic_sim={dense_sim:.2f}).",
        )

    @staticmethod
    def resolve_citations(
        answer: str,
        candidates: list[RetrievalCandidate],
    ) -> list[CitationRef]:
        """Resolve all valid inline ``[doc_id:chunk_idx]`` citations in ``answer``."""
        by_id = {c.chunk.chunk_id: c for c in candidates}
        seen: list[str] = []
        refs: list[CitationRef] = []
        for key in CITATION_RE.findall(answer):
            if key in seen or key not in by_id:
                continue
            seen.append(key)
            cand = by_id[key]
            excerpt = cand.chunk.text[:240].strip()
            if len(cand.chunk.text) > 240:
                excerpt += "..."
            refs.append(
                CitationRef(
                    citation_key=key,
                    doc_id=cand.chunk.doc_id,
                    chunk_idx=cand.chunk.chunk_idx,
                    title=cand.chunk.title,
                    heading_path=list(cand.chunk.heading_path),
                    excerpt=excerpt,
                    rerank_score=cand.rerank_score,
                )
            )
        return refs
