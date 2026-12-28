"""Technical-aware tokenization, stopword filtering, and n-gram extraction."""

from __future__ import annotations

import re

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "up",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

# Captures technical identifiers such as AES-256-GCM, HTTP_429, SEV-1, 99.95%, p99, v1/query
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._\-/][A-Za-z0-9]+)*%?")
_SUBTOKEN_SPLIT_RE = re.compile(r"[._\-/]+")


def tokenize(
    text: str,
    *,
    remove_stopwords: bool = True,
    include_subtokens: bool = True,
) -> list[str]:
    """Tokenize text while preserving technical codes and optional sub-tokens."""
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        cleaned = match.rstrip("%")
        if not cleaned:
            continue
        if remove_stopwords and cleaned in STOPWORDS:
            continue
        tokens.append(cleaned)
        if include_subtokens and any(ch in cleaned for ch in ("-", "_", ".", "/")):
            for sub in _SUBTOKEN_SPLIT_RE.split(cleaned):
                if not sub or sub == cleaned:
                    continue
                if remove_stopwords and sub in STOPWORDS:
                    continue
                tokens.append(sub)
    return tokens


def extract_char_ngrams(token: str, min_n: int = 3, max_n: int = 4) -> list[str]:
    """Generate character n-grams for morphological similarity in feature hashing."""
    if len(token) < min_n:
        return []
    padded = f"<{token}>"
    ngrams: list[str] = []
    for n in range(min_n, max_n + 1):
        if len(padded) < n:
            continue
        for idx in range(len(padded) - n + 1):
            ngrams.append(padded[idx : idx + n])
    return ngrams
