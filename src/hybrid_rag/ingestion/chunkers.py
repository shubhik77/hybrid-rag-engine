"""Document chunking strategies: recursive structure-aware and sentence-boundary semantic."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Literal

from hybrid_rag.models import Chunk, ParsedDocument, ParsedSection

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-/.]*")


def _approx_token_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting newlines and markdown bullets."""
    sentences: list[str] = []
    for paragraph in re.split(r"\n{2,}", text.strip()):
        para = paragraph.strip()
        if not para:
            continue
        lines = [line.strip() for line in para.splitlines() if line.strip()]
        # Preserve list items or code lines as discrete units
        if len(lines) > 1 and all(
            line.startswith(("-", "*", "+", "|")) or re.match(r"^\d+\.\s", line)
            for line in lines
        ):
            sentences.extend(lines)
            continue

        joined = " ".join(lines)
        parts = _SENTENCE_SPLIT_RE.split(joined)
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


class BaseChunker(ABC):
    """Abstract base class for document chunkers."""

    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, doc: ParsedDocument, collection: str) -> list[Chunk]:
        """Split a parsed document into indexed chunks."""


class RecursiveStructureChunker(BaseChunker):
    """Structure-aware recursive splitter that preserves heading breadcrumbs and overlap."""

    _SEPARATORS = ("\n\n", "\n", ". ", "; ", " ")

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        include_heading_prefix: bool = True,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.include_heading_prefix = include_heading_prefix

    def chunk(self, doc: ParsedDocument, collection: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        cursor = 0
        chunk_idx = 0

        for section in doc.sections:
            section_text = section.text.strip()
            if not section_text:
                continue

            prefix = ""
            if self.include_heading_prefix and section.heading_path:
                breadcrumb = " > ".join(section.heading_path)
                prefix = f"[{breadcrumb}]\n"

            effective_budget = max(80, self.chunk_size - len(prefix))
            effective_overlap = min(self.chunk_overlap, effective_budget // 2)
            raw_pieces = self._split_recursive(section_text, effective_budget, effective_overlap)

            for piece in raw_pieces:
                body = piece.strip()
                if not body:
                    continue
                full_text = f"{prefix}{body}" if prefix else body
                start_char = cursor
                end_char = start_char + len(body)
                cursor = max(end_char - effective_overlap, start_char + 1)

                chunk_metadata = dict(doc.metadata)
                chunk_metadata["heading_path"] = list(section.heading_path)
                chunk_metadata["title"] = doc.title

                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}:{chunk_idx}",
                        doc_id=doc.doc_id,
                        chunk_idx=chunk_idx,
                        collection=collection,
                        text=full_text,
                        title=doc.title,
                        heading_path=list(section.heading_path),
                        start_char=start_char,
                        end_char=end_char,
                        token_count=_approx_token_count(full_text),
                        content_hash=doc.content_hash,
                        metadata=chunk_metadata,
                    )
                )
                chunk_idx += 1

        return chunks

    def _split_recursive(self, text: str, max_len: int, overlap: int) -> list[str]:
        if len(text) <= max_len:
            return [text]

        # Pick the coarsest separator present in the text
        chosen_sep = ""
        for sep in self._SEPARATORS:
            if sep in text:
                chosen_sep = sep
                break

        if not chosen_sep:
            return self._window_slice(text, max_len, overlap)

        units = [u for u in text.split(chosen_sep) if u.strip()]
        normalized_units: list[str] = []
        for unit in units:
            if len(unit) <= max_len:
                normalized_units.append(unit)
            else:
                # Recurse with finer separators
                next_idx = self._SEPARATORS.index(chosen_sep) + 1
                sub_pieces = self._split_with_separators(unit, max_len, overlap, self._SEPARATORS[next_idx:])
                normalized_units.extend(sub_pieces)

        return self._merge_units(normalized_units, chosen_sep, max_len, overlap)

    def _split_with_separators(
        self, text: str, max_len: int, overlap: int, separators: tuple[str, ...]
    ) -> list[str]:
        if len(text) <= max_len:
            return [text]
        for idx, sep in enumerate(separators):
            if sep in text:
                units = [u for u in text.split(sep) if u.strip()]
                expanded: list[str] = []
                for unit in units:
                    if len(unit) <= max_len:
                        expanded.append(unit)
                    else:
                        expanded.extend(
                            self._split_with_separators(unit, max_len, overlap, separators[idx + 1 :])
                        )
                return self._merge_units(expanded, sep, max_len, overlap)
        return self._window_slice(text, max_len, overlap)

    @staticmethod
    def _window_slice(text: str, max_len: int, overlap: int) -> list[str]:
        step = max(1, max_len - overlap)
        pieces: list[str] = []
        for start in range(0, len(text), step):
            piece = text[start : start + max_len].strip()
            if piece:
                pieces.append(piece)
            if start + max_len >= len(text):
                break
        return pieces

    @staticmethod
    def _merge_units(units: list[str], sep: str, max_len: int, overlap: int) -> list[str]:
        """Greedily pack units up to max_len and carry trailing overlap into the next chunk."""
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for unit in units:
            addition = len(unit) + (len(sep) if current else 0)
            if current and current_len + addition > max_len:
                joined = sep.join(current).strip()
                if joined:
                    chunks.append(joined)
                # Build trailing overlap from previous units
                overlap_units: list[str] = []
                overlap_len = 0
                if overlap > 0:
                    for prev_unit in reversed(current):
                        extra = len(prev_unit) + (len(sep) if overlap_units else 0)
                        if overlap_units and overlap_len + extra > overlap:
                            break
                        if len(prev_unit) > overlap and not overlap_units:
                            overlap_units.append(prev_unit[-overlap:].lstrip())
                            overlap_len = len(overlap_units[-1])
                            break
                        overlap_units.insert(0, prev_unit)
                        overlap_len += extra
                current = overlap_units
                current_len = len(sep.join(current)) if current else 0

            current.append(unit)
            current_len = len(sep.join(current))

        if current:
            joined = sep.join(current).strip()
            if joined:
                chunks.append(joined)

        return chunks


class SentenceSemanticChunker(BaseChunker):
    """Sentence-boundary semantic chunker grouping adjacent sentences by lexical coherence."""

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        similarity_threshold: float = 0.12,
        min_chunk_chars: int = 120,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.similarity_threshold = similarity_threshold
        self.min_chunk_chars = min_chunk_chars

    @staticmethod
    def _sentence_tf(sentence: str) -> Counter[str]:
        from hybrid_rag.retrieval.tokenizer import extract_char_ngrams, tokenize

        tokens = tokenize(sentence, remove_stopwords=True, include_subtokens=True)
        counts: Counter[str] = Counter()
        for tok in tokens:
            counts[f"w:{tok}"] += 2
            for ng in extract_char_ngrams(tok, min_n=4, max_n=4):
                counts[f"c:{ng}"] += 1
        return counts

    @staticmethod
    def _cosine(a: Counter[str], b: Counter[str]) -> float:
        if not a or not b:
            return 0.0
        common = set(a.keys()) & set(b.keys())
        dot = sum(a[k] * b[k] for k in common)
        if dot == 0:
            return 0.0
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def chunk(self, doc: ParsedDocument, collection: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        chunk_idx = 0
        cursor = 0

        for section in doc.sections:
            sentences = _split_sentences(section.text)
            if not sentences:
                continue

            prefix = f"[{' > '.join(section.heading_path)}]\n" if section.heading_path else ""
            budget = max(100, self.chunk_size - len(prefix))

            grouped = self._group_sentences(sentences, budget)
            for piece in grouped:
                full_text = f"{prefix}{piece}" if prefix else piece
                start_char = cursor
                end_char = start_char + len(piece)
                cursor = end_char + 1

                chunk_metadata = dict(doc.metadata)
                chunk_metadata["heading_path"] = list(section.heading_path)
                chunk_metadata["title"] = doc.title

                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}:{chunk_idx}",
                        doc_id=doc.doc_id,
                        chunk_idx=chunk_idx,
                        collection=collection,
                        text=full_text,
                        title=doc.title,
                        heading_path=list(section.heading_path),
                        start_char=start_char,
                        end_char=end_char,
                        token_count=_approx_token_count(full_text),
                        content_hash=doc.content_hash,
                        metadata=chunk_metadata,
                    )
                )
                chunk_idx += 1

        return chunks

    def _group_sentences(self, sentences: list[str], budget: int) -> list[str]:
        groups: list[list[str]] = []
        current: list[str] = []
        current_vec: Counter[str] = Counter()
        current_len = 0

        for sentence in sentences:
            sent_vec = self._sentence_tf(sentence)
            sent_len = len(sentence)

            if not current:
                current = [sentence]
                current_vec = Counter(sent_vec)
                current_len = sent_len
                continue

            sim = self._cosine(current_vec, sent_vec)
            exceeds_budget = current_len + 1 + sent_len > budget
            semantic_break = current_len >= self.min_chunk_chars and sim < self.similarity_threshold

            if exceeds_budget or semantic_break:
                groups.append(current)
                # Sentence-level overlap when configured
                overlap_sents: list[str] = []
                overlap_len = 0
                if self.chunk_overlap > 0:
                    for prev in reversed(current):
                        if overlap_sents and overlap_len + len(prev) + 1 > self.chunk_overlap:
                            break
                        if len(prev) <= self.chunk_overlap or not overlap_sents:
                            overlap_sents.insert(0, prev)
                            overlap_len += len(prev) + 1
                current = overlap_sents + [sentence]
                current_vec = Counter()
                for s in current:
                    current_vec.update(self._sentence_tf(s))
                current_len = len(" ".join(current))
            else:
                current.append(sentence)
                current_vec.update(sent_vec)
                current_len += 1 + sent_len

        if current:
            groups.append(current)

        return [" ".join(g).strip() for g in groups if g]


def build_chunker(
    strategy: Literal["recursive", "semantic"] = "recursive",
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> BaseChunker:
    """Factory returning the configured chunker implementation."""
    if strategy == "semantic":
        return SentenceSemanticChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return RecursiveStructureChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
