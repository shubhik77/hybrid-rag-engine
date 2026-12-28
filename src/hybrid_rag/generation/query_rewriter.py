"""Query analysis, sub-query decomposition, and domain synonym expansion."""

from __future__ import annotations

import re

from hybrid_rag.models import QueryPlan
from hybrid_rag.retrieval.tokenizer import tokenize

_DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "k8s": ["kubernetes", "deployment", "pod"],
    "kubernetes": ["k8s", "pod", "rollout"],
    "pii": ["personally identifiable information", "sensitive data", "redaction"],
    "gdpr": ["erasure", "right to be forgotten", "privacy"],
    "sla": ["service level agreement", "uptime", "service credit"],
    "slo": ["service level objective", "uptime"],
    "sev-1": ["severity 1", "critical incident", "pagerduty"],
    "sev1": ["sev-1", "severity 1", "critical incident"],
    "sev-2": ["severity 2", "high severity incident"],
    "mtta": ["mean time to acknowledge", "acknowledgement"],
    "mttr": ["mean time to resolve", "mitigation"],
    "429": ["too many requests", "rate limit", "retry-after"],
    "throttling": ["rate limiting", "token bucket", "429"],
    "rate": ["quota", "throttling", "token bucket"],
    "canary": ["progressive delivery", "argo rollouts", "rollback"],
    "hpa": ["horizontal pod autoscaler", "autoscaling"],
    "pdb": ["pod disruption budget", "availability"],
    "encryption": ["aes-256-gcm", "kms", "tls"],
    "overage": ["billing", "usage", "invoice"],
    "refund": ["service credit", "billing credit"],
    "postmortem": ["rca", "root cause analysis", "blameless"],
}

_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:\?\s+|;\s+|\band also\b|\bas well as\b)\s*", re.IGNORECASE)


class QueryAnalyzerExpander:
    """Analyzes user queries, detects intent, decomposes multi-part queries, and expands terms."""

    def __init__(self, synonyms: dict[str, list[str]] | None = None) -> None:
        self._synonyms = synonyms if synonyms is not None else dict(_DOMAIN_SYNONYMS)

    def analyze(self, query: str, *, expand: bool = True) -> QueryPlan:
        """Build a structured ``QueryPlan`` for downstream hybrid retrieval."""
        normalized = " ".join(query.strip().split())
        intent = self._classify_intent(normalized)

        if not expand:
            return QueryPlan(
                original_query=query,
                normalized_query=normalized,
                sub_queries=[normalized] if normalized else [],
                expanded_terms=[],
                intent=intent,
            )

        sub_queries = self._decompose(normalized)
        expanded_terms = self._expand_terms(normalized)

        if expanded_terms:
            augmented = f"{normalized} {' '.join(expanded_terms[:6])}".strip()
            if augmented not in sub_queries:
                sub_queries.append(augmented)

        return QueryPlan(
            original_query=query,
            normalized_query=normalized,
            sub_queries=sub_queries or ([normalized] if normalized else []),
            expanded_terms=expanded_terms,
            intent=intent,
        )

    @staticmethod
    def _classify_intent(query: str) -> str:
        lower = query.lower()
        if any(kw in lower for kw in ("how to", "steps", "runbook", "rollback", "deploy", "configure")):
            return "procedural"
        if any(kw in lower for kw in ("policy", "compliance", "sla", "gdpr", "pii", "credit", "retention")):
            return "policy"
        if any(kw in lower for kw in ("compare", "difference", "versus", "vs")):
            return "comparison"
        if any(kw in lower for kw in ("error", "429", "outage", "incident", "sev-1", "fail")):
            return "troubleshooting"
        return "factual"

    @staticmethod
    def _decompose(query: str) -> list[str]:
        if not query:
            return []
        results: list[str] = [query]
        # Split on explicit multi-question delimiters first
        parts = [p.strip(" ?;.,") for p in _CLAUSE_SPLIT_RE.split(query) if p.strip(" ?;.,")]
        if len(parts) > 1:
            for part in parts:
                if len(part.split()) >= 3 and part not in results:
                    results.append(part)
        elif " and " in query.lower() and len(query.split()) >= 8:
            # Split compound questions joined by " and " when both halves are substantive
            halves = re.split(r"\s+and\s+", query, maxsplit=1, flags=re.IGNORECASE)
            if len(halves) == 2 and all(len(h.strip().split()) >= 3 for h in halves):
                for half in halves:
                    cleaned = half.strip(" ?;.,")
                    if cleaned not in results:
                        results.append(cleaned)
        return results

    def _expand_terms(self, query: str) -> list[str]:
        tokens = tokenize(query, remove_stopwords=True, include_subtokens=True)
        existing = set(tokens)
        expanded: list[str] = []
        for token in tokens:
            for syn in self._synonyms.get(token, []):
                if syn.lower() not in existing and syn not in expanded:
                    expanded.append(syn)
        return expanded
