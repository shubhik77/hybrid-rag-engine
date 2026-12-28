"""Reciprocal Rank Fusion (RRF) for combining lexical and dense ranked lists."""

from __future__ import annotations

from typing import Optional

from hybrid_rag.models import Chunk, RetrievalCandidate


class ReciprocalRankFusion:
    """Weighted Reciprocal Rank Fusion combining BM25 and dense vector rankings.

    For each chunk appearing in BM25 (rank r_b) and/or Vector (rank r_v) lists:
        rrf_score = (1 - alpha) * (1 / (k + r_b)) + alpha * (1 / (k + r_v))
    """

    def __init__(self, k: int = 60, alpha: float = 0.5) -> None:
        if k <= 0:
            raise ValueError("RRF constant k must be positive")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("RRF alpha must be within [0.0, 1.0]")
        self.k = k
        self.alpha = alpha

    def fuse(
        self,
        bm25_results: list[tuple[Chunk, float]],
        vector_results: list[tuple[Chunk, float]],
        *,
        top_k: int = 10,
        alpha: Optional[float] = None,
        k: Optional[int] = None,
        query_label: Optional[str] = None,
    ) -> list[RetrievalCandidate]:
        """Fuse BM25 and dense results with full rank and score provenance."""
        eff_k = k if k is not None else self.k
        eff_alpha = alpha if alpha is not None else self.alpha

        merged: dict[str, RetrievalCandidate] = {}

        for rank, (chunk, score) in enumerate(bm25_results, start=1):
            rrf_part = (1.0 - eff_alpha) / (eff_k + rank)
            merged[chunk.chunk_id] = RetrievalCandidate(
                chunk=chunk,
                bm25_rank=rank,
                bm25_score=score,
                rrf_score=rrf_part,
                matched_queries=[query_label] if query_label else [],
            )

        for rank, (chunk, score) in enumerate(vector_results, start=1):
            rrf_part = eff_alpha / (eff_k + rank)
            if chunk.chunk_id in merged:
                cand = merged[chunk.chunk_id]
                cand.vector_rank = rank
                cand.vector_score = score
                cand.rrf_score += rrf_part
            else:
                merged[chunk.chunk_id] = RetrievalCandidate(
                    chunk=chunk,
                    vector_rank=rank,
                    vector_score=score,
                    rrf_score=rrf_part,
                    matched_queries=[query_label] if query_label else [],
                )

        ranked = sorted(
            merged.values(),
            key=lambda c: (-c.rrf_score, -(c.bm25_score + c.vector_score), c.chunk.chunk_id),
        )[:top_k]

        for cand in ranked:
            cand.rrf_score = round(cand.rrf_score, 6)
        return ranked

    @staticmethod
    def merge_multi_query(
        candidate_lists: list[list[RetrievalCandidate]],
        top_k: int = 15,
    ) -> list[RetrievalCandidate]:
        """Aggregate fused candidates across expanded sub-queries."""
        combined: dict[str, RetrievalCandidate] = {}

        for idx, candidates in enumerate(candidate_lists):
            # Primary original query receives full weight; expanded sub-queries receive 0.75 weight
            weight = 1.0 if idx == 0 else 0.75
            for cand in candidates:
                cid = cand.chunk.chunk_id
                if cid not in combined:
                    clone = cand.model_copy(deep=True)
                    clone.rrf_score = cand.rrf_score * weight
                    combined[cid] = clone
                else:
                    existing = combined[cid]
                    existing.rrf_score += cand.rrf_score * weight
                    if cand.bm25_rank is not None and (
                        existing.bm25_rank is None or cand.bm25_rank < existing.bm25_rank
                    ):
                        existing.bm25_rank = cand.bm25_rank
                    existing.bm25_score = max(existing.bm25_score, cand.bm25_score)
                    if cand.vector_rank is not None and (
                        existing.vector_rank is None or cand.vector_rank < existing.vector_rank
                    ):
                        existing.vector_rank = cand.vector_rank
                    existing.vector_score = max(existing.vector_score, cand.vector_score)
                    for q in cand.matched_queries:
                        if q not in existing.matched_queries:
                            existing.matched_queries.append(q)

        ranked = sorted(
            combined.values(),
            key=lambda c: (-c.rrf_score, c.chunk.chunk_id),
        )[:top_k]
        for cand in ranked:
            cand.rrf_score = round(cand.rrf_score, 6)
        return ranked
