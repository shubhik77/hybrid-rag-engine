"""Cross-encoder style rerankers: built-in heuristic proximity reranker and Cohere HTTP adapter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import httpx

from hybrid_rag.config import Settings
from hybrid_rag.models import RetrievalCandidate
from hybrid_rag.retrieval.tokenizer import tokenize


class BaseReranker(ABC):
    """Pluggable interface for second-stage retrieval reranking."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        top_n: int = 5,
    ) -> list[RetrievalCandidate]:
        """Score and re-order candidates for ``query``."""


class HeuristicCrossEncoderReranker(BaseReranker):
    """Lexical-proximity + semantic-overlap cross-encoder style reranker.

    Scores each (query, chunk) pair in [0.0, 1.0] combining:
    - Query token coverage (fraction of distinct query content terms matched)
    - Contiguous bigram / exact phrase match bonus
    - Minimum window proximity of matched query terms within the chunk
    - Structural heading / document title alignment
    - Dense vector cosine similarity and normalized RRF fusion prior
    """

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        top_n: int = 5,
    ) -> list[RetrievalCandidate]:
        if not candidates or top_n <= 0:
            return []

        q_tokens = tokenize(query, remove_stopwords=True, include_subtokens=True)
        unique_q = list(dict.fromkeys(q_tokens))
        q_bigrams = {(q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)}
        max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0

        rescored: list[RetrievalCandidate] = []
        for cand in candidates:
            chunk_tokens = tokenize(cand.chunk.text, remove_stopwords=True, include_subtokens=True)
            chunk_set = set(chunk_tokens)
            chunk_stems = {t[:5] for t in chunk_set if len(t) >= 5}

            # 1. Query term coverage (exact + morphological root match)
            matched_terms: list[str] = []
            coverage_sum = 0.0
            for t in unique_q:
                if t in chunk_set:
                    matched_terms.append(t)
                    coverage_sum += 1.0
                elif len(t) >= 5 and t[:5] in chunk_stems:
                    matched_terms.append(t)
                    coverage_sum += 0.8
            coverage = (coverage_sum / len(unique_q)) if unique_q else 0.0

            # 2. Bigram / phrase overlap
            if q_bigrams and len(chunk_tokens) >= 2:
                c_bigrams = {(chunk_tokens[i], chunk_tokens[i + 1]) for i in range(len(chunk_tokens) - 1)}
                phrase_score = len(q_bigrams & c_bigrams) / len(q_bigrams)
            else:
                phrase_score = 0.0

            # 3. Term proximity (compactness of smallest window covering matched query terms)
            proximity = self._proximity_score(matched_terms, chunk_tokens, total_query_terms=len(unique_q))

            # 4. Heading & title alignment
            heading_text = " ".join([cand.chunk.title, *cand.chunk.heading_path])
            heading_tokens = set(tokenize(heading_text, remove_stopwords=True, include_subtokens=True))
            heading_match = (len(set(unique_q) & heading_tokens) / len(unique_q)) if unique_q else 0.0

            # 5. Semantic & RRF signals
            vec_sim = max(0.0, cand.vector_score)
            rrf_norm = min(1.0, cand.rrf_score / max_rrf) if max_rrf > 0 else 0.0

            # Gate RRF prior by actual lexical/semantic relevance so unrelated chunks stay low-confidence
            relevance_gate = min(1.0, coverage + max(0.0, vec_sim - 0.15))
            raw_score = (
                0.36 * coverage
                + 0.14 * phrase_score
                + 0.14 * proximity
                + 0.10 * heading_match
                + 0.20 * vec_sim
                + 0.06 * rrf_norm * relevance_gate
            )
            # Bonus when both lexical (BM25) and dense vector retrieval agreed on this chunk
            if cand.bm25_rank is not None and cand.vector_rank is not None and coverage > 0.0:
                raw_score += 0.06 * min(1.0, coverage)

            updated = cand.model_copy(deep=True)
            updated.rerank_score = round(min(1.0, max(0.0, raw_score)), 6)
            rescored.append(updated)

        rescored.sort(key=lambda c: (-c.rerank_score, -c.rrf_score, c.chunk.chunk_id))
        return rescored[:top_n]

    @staticmethod
    def _proximity_score(
        matched_terms: list[str],
        doc_tokens: list[str],
        total_query_terms: int = 1,
    ) -> float:
        """Compute proximity in [0, 1] based on minimum span containing matched terms."""
        if not matched_terms:
            return 0.0
        if len(matched_terms) == 1:
            return 0.65 if total_query_terms <= 1 else 0.30 * (1.0 / total_query_terms)

        target = set(matched_terms)
        positions = [idx for idx, tok in enumerate(doc_tokens) if tok in target]
        if len(positions) < 2:
            return 0.5

        # Sliding window over matching positions to find minimum span containing all matched terms
        counts: dict[str, int] = {}
        left = 0
        best_span = len(doc_tokens) + 1
        needed = len(target)
        formed = 0

        for right, pos in enumerate(positions):
            tok = doc_tokens[pos]
            counts[tok] = counts.get(tok, 0) + 1
            if counts[tok] == 1:
                formed += 1

            while formed == needed and left <= right:
                span = positions[right] - positions[left] + 1
                if span < best_span:
                    best_span = span
                left_tok = doc_tokens[positions[left]]
                counts[left_tok] -= 1
                if counts[left_tok] == 0:
                    formed -= 1
                left += 1

        if best_span > len(doc_tokens):
            return 0.3
        # Ideal span equals len(target); decays smoothly as terms spread apart
        return min(1.0, len(target) / best_span)


class HttpCohereReranker(BaseReranker):
    """HTTP reranker compatible with Cohere /v1/rerank and Jina/vLLM rerank APIs."""

    def __init__(
        self,
        api_key: str,
        url: str = "https://api.cohere.com/v1/rerank",
        model: str = "rerank-english-v3.0",
        timeout: float = 20.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._api_key = api_key
        self._url = url
        self._model = model
        self._timeout = timeout
        self._http_client = http_client

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        top_n: int = 5,
    ) -> list[RetrievalCandidate]:
        if not candidates or top_n <= 0:
            return []

        payload = {
            "model": self._model,
            "query": query,
            "documents": [c.chunk.text for c in candidates],
            "top_n": min(top_n, len(candidates)),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._http_client is not None:
            resp = self._http_client.post(self._url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(self._url, headers=headers, json=payload)
        resp.raise_for_status()
        results = resp.json().get("results", [])

        reranked: list[RetrievalCandidate] = []
        for item in results:
            idx = int(item["index"])
            score = float(item["relevance_score"])
            cand = candidates[idx].model_copy(deep=True)
            cand.rerank_score = round(min(1.0, max(0.0, score)), 6)
            reranked.append(cand)

        reranked.sort(key=lambda c: -c.rerank_score)
        return reranked[:top_n]


def build_reranker(settings: Settings) -> BaseReranker:
    """Instantiate the configured reranker implementation."""
    if settings.reranker_provider == "cohere":
        if not settings.cohere_api_key:
            raise ValueError("HYBRID_RAG_COHERE_API_KEY is required for cohere reranker")
        return HttpCohereReranker(
            api_key=settings.cohere_api_key,
            url=settings.cohere_rerank_url,
            model=settings.cohere_rerank_model,
        )
    return HeuristicCrossEncoderReranker()
