"""Grounded answer synthesizers: deterministic local extractive + live OpenAI/Anthropic."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Iterator, Optional

import httpx

from hybrid_rag.config import Settings
from hybrid_rag.models import QueryPlan, RetrievalCandidate
from hybrid_rag.retrieval.tokenizer import tokenize

_HEADING_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*\n?")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")

GROUNDED_SYSTEM_PROMPT = (
    "You are a precise enterprise knowledge assistant. Answer the user's question using ONLY "
    "the provided context chunks. Every factual sentence MUST end with one or more inline "
    "citations in the exact format [doc_id:chunk_idx] corresponding to the supporting chunk(s). "
    "Never invent facts, numbers, or citations. If the context does not contain enough evidence, "
    "explicitly state that the indexed documents do not contain sufficient information."
)


def format_context_block(candidates: list[RetrievalCandidate]) -> str:
    """Format retrieved chunks with explicit citation headers for LLM prompts."""
    blocks: list[str] = []
    for cand in candidates:
        heading = " > ".join(cand.chunk.heading_path) if cand.chunk.heading_path else cand.chunk.title
        blocks.append(
            f"SOURCE [{cand.chunk.chunk_id}] (Title: {cand.chunk.title} | Section: {heading}):\n"
            f"{cand.chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


class BaseSynthesizer(ABC):
    """Abstract base class for grounded answer generation."""

    @abstractmethod
    def synthesize(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        query_plan: Optional[QueryPlan] = None,
    ) -> str:
        """Generate a grounded answer with inline ``[doc_id:chunk_idx]`` citations."""

    def stream_synthesize(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        query_plan: Optional[QueryPlan] = None,
    ) -> Iterator[str]:
        """Yield answer tokens/chunks incrementally for SSE streaming."""
        answer = self.synthesize(query, candidates, query_plan=query_plan)
        words = answer.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")


class LocalGroundedSynthesizer(BaseSynthesizer):
    """Deterministic extractive synthesizer producing strictly cited grounded answers.

    Extracts the highest-relevance factual sentences across top reranked chunks,
    deduplicates near-identical statements, and attaches exact ``[doc_id:chunk_idx]``
    inline citations to every claim so downstream verification achieves high precision
    with zero external API cost.
    """

    def __init__(self, max_sentences: int = 4) -> None:
        self.max_sentences = max_sentences

    def synthesize(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        query_plan: Optional[QueryPlan] = None,
    ) -> str:
        if not candidates:
            return "Insufficient evidence in the indexed corpus to answer this question."

        query_tokens = set(tokenize(query, remove_stopwords=True, include_subtokens=True))
        expanded_tokens = (
            set(tokenize(" ".join(query_plan.expanded_terms), remove_stopwords=True))
            if query_plan and query_plan.expanded_terms
            else set()
        )

        scored_sentences: list[tuple[float, int, str, str]] = []
        order = 0

        for cand in candidates:
            body = _HEADING_PREFIX_RE.sub("", cand.chunk.text).strip()
            raw_sentences = self._extract_sentences(body)
            for sent in raw_sentences:
                cleaned = self._clean_sentence(sent)
                if len(cleaned) < 20:
                    continue
                sent_tokens = set(tokenize(cleaned, remove_stopwords=True, include_subtokens=True))
                if not sent_tokens:
                    continue
                direct_overlap = len(query_tokens & sent_tokens) / max(1, len(query_tokens))
                expanded_overlap = (
                    len(expanded_tokens & sent_tokens) / max(1, len(expanded_tokens))
                    if expanded_tokens
                    else 0.0
                )
                score = (
                    0.55 * direct_overlap
                    + 0.15 * expanded_overlap
                    + 0.30 * cand.rerank_score
                )
                scored_sentences.append((score, order, cleaned, cand.chunk.chunk_id))
                order += 1

        if not scored_sentences:
            top = candidates[0]
            fallback = _HEADING_PREFIX_RE.sub("", top.chunk.text).strip().splitlines()[0]
            return f"{self._ensure_period(fallback)} [{top.chunk.chunk_id}]"

        scored_sentences.sort(key=lambda item: (-item[0], item[1]))

        selected: list[tuple[str, str]] = []
        seen_token_sets: list[set[str]] = []

        for score, _ord, sentence, chunk_id in scored_sentences:
            if len(selected) >= self.max_sentences:
                break
            sent_tokens = set(tokenize(sentence, remove_stopwords=True, include_subtokens=True))
            # Avoid near-duplicate statements from overlapping chunks
            if any(self._jaccard(sent_tokens, prev) >= 0.72 for prev in seen_token_sets):
                continue
            selected.append((sentence, chunk_id))
            seen_token_sets.append(sent_tokens)

        rendered = [
            f"{self._ensure_period(sentence)} [{chunk_id}]"
            for sentence, chunk_id in selected
        ]
        return " ".join(rendered)

    @staticmethod
    def _extract_sentences(text: str) -> list[str]:
        units: list[str] = []
        for block in text.splitlines():
            line = block.strip()
            if not line or line.startswith("```") or line.startswith("|---"):
                continue
            # Handle markdown table rows gracefully
            if line.startswith("|") and line.endswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|") if c.strip()]
                if len(cells) >= 2:
                    units.append(": ".join(cells))
                continue
            # Strip bullet prefix
            line = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", line)
            for part in _SENTENCE_BREAK_RE.split(line):
                cleaned = part.strip()
                if cleaned:
                    units.append(cleaned)
        return units

    @staticmethod
    def _clean_sentence(sentence: str) -> str:
        # Remove inline markdown bold/code formatting artifacts for crisp prose
        cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", sentence)
        cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
        return " ".join(cleaned.split()).strip()

    @staticmethod
    def _ensure_period(text: str) -> str:
        stripped = text.rstrip(" \t\n\r:;,")
        if not stripped:
            return stripped
        if stripped[-1] in ".!?":
            return stripped
        return stripped + "."

    @staticmethod
    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)


class OpenAISynthesizer(BaseSynthesizer):
    """Live OpenAI Chat Completions synthesizer over HTTPX."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 45.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._http_client = http_client

    def synthesize(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        query_plan: Optional[QueryPlan] = None,
    ) -> str:
        context = format_context_block(candidates)
        payload = {
            "model": self._model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if self._http_client is not None:
            resp = self._http_client.post(f"{self._base_url}/chat/completions", headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(f"{self._base_url}/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class AnthropicSynthesizer(BaseSynthesizer):
    """Live Anthropic Messages API synthesizer over HTTPX."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-sonnet-20241022",
        base_url: str = "https://api.anthropic.com/v1",
        timeout: float = 45.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._http_client = http_client

    def synthesize(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        query_plan: Optional[QueryPlan] = None,
    ) -> str:
        context = format_context_block(candidates)
        payload = {
            "model": self._model,
            "max_tokens": 1024,
            "temperature": 0.1,
            "system": GROUNDED_SYSTEM_PROMPT,
            "messages": [
                {"role": "user", "content": f"Question: {query}\n\nContext:\n{context}"}
            ],
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        if self._http_client is not None:
            resp = self._http_client.post(f"{self._base_url}/messages", headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(f"{self._base_url}/messages", headers=headers, json=payload)
        resp.raise_for_status()
        content_blocks = resp.json().get("content", [])
        return "".join(block.get("text", "") for block in content_blocks if block.get("type") == "text").strip()


def build_synthesizer(settings: Settings) -> BaseSynthesizer:
    """Instantiate the configured answer synthesizer."""
    if settings.synthesizer_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("HYBRID_RAG_OPENAI_API_KEY is required for openai synthesizer")
        return OpenAISynthesizer(
            api_key=settings.openai_api_key,
            model=settings.openai_chat_model,
            base_url=settings.openai_base_url,
        )
    if settings.synthesizer_provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("HYBRID_RAG_ANTHROPIC_API_KEY is required for anthropic synthesizer")
        return AnthropicSynthesizer(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            base_url=settings.anthropic_base_url,
        )
    return LocalGroundedSynthesizer()
