"""Pure-Python Okapi BM25 lexical index with metadata filtering and atomic updates."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Optional

from hybrid_rag.models import Chunk, MetadataFilter
from hybrid_rag.retrieval.tokenizer import tokenize


class BM25Index:
    """In-memory Okapi BM25 index supporting incremental indexing and atomic doc deletion."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, Chunk] = {}
        self._doc_tf: dict[str, Counter[str]] = {}
        self._doc_len: dict[str, int] = {}
        self._inverted: dict[str, set[str]] = defaultdict(set)
        self._total_tokens: int = 0

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def avgdl(self) -> float:
        return (self._total_tokens / len(self._chunks)) if self._chunks else 0.0

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Insert or overwrite chunks in the inverted index."""
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                self._remove_chunk_id(chunk.chunk_id)

            tokens = tokenize(chunk.text, remove_stopwords=True, include_subtokens=True)
            tf = Counter(tokens)
            self._chunks[chunk.chunk_id] = chunk
            self._doc_tf[chunk.chunk_id] = tf
            self._doc_len[chunk.chunk_id] = len(tokens)
            self._total_tokens += len(tokens)
            for term in tf:
                self._inverted[term].add(chunk.chunk_id)

    def remove_document(self, doc_id: str) -> int:
        """Atomically remove all chunks belonging to ``doc_id``."""
        to_remove = [cid for cid, ch in self._chunks.items() if ch.doc_id == doc_id]
        for cid in to_remove:
            self._remove_chunk_id(cid)
        return len(to_remove)

    def _remove_chunk_id(self, chunk_id: str) -> None:
        tf = self._doc_tf.pop(chunk_id, None)
        length = self._doc_len.pop(chunk_id, 0)
        self._chunks.pop(chunk_id, None)
        self._total_tokens = max(0, self._total_tokens - length)
        if tf:
            for term in tf:
                postings = self._inverted.get(term)
                if postings is not None:
                    postings.discard(chunk_id)
                    if not postings:
                        del self._inverted[term]

    def _idf(self, term: str) -> float:
        n_docs = len(self._chunks)
        if n_docs == 0:
            return 0.0
        df = len(self._inverted.get(term, ()))
        if df == 0:
            return 0.0
        # Smoothed Okapi BM25+ IDF guarantees strictly positive weights even on small collections
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: Optional[MetadataFilter] = None,
    ) -> list[tuple[Chunk, float]]:
        """Score matching chunks with Okapi BM25 and return top-k descending."""
        if not self._chunks or top_k <= 0:
            return []

        query_terms = tokenize(query, remove_stopwords=True, include_subtokens=True)
        if not query_terms:
            return []

        avgdl = self.avgdl or 1.0
        scores: dict[str, float] = defaultdict(float)

        for term, q_freq in Counter(query_terms).items():
            postings = self._inverted.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for chunk_id in postings:
                chunk = self._chunks[chunk_id]
                if metadata_filter is not None and not metadata_filter.matches(chunk.metadata, chunk.doc_id):
                    continue
                tf = self._doc_tf[chunk_id][term]
                dl = self._doc_len[chunk_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                term_score = idf * ((tf * (self.k1 + 1.0)) / denom)
                # Slight boost when query repeats an important term
                scores[chunk_id] += term_score * (1.0 + 0.1 * (q_freq - 1))

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [(self._chunks[cid], round(score, 6)) for cid, score in ranked]

    def clear(self) -> None:
        self._chunks.clear()
        self._doc_tf.clear()
        self._doc_len.clear()
        self._inverted.clear()
        self._total_tokens = 0
