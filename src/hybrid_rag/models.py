"""Domain models for documents, chunks, retrieval, generation, and verification."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class RawDocument(BaseModel):
    """Raw input document prior to parsing and chunking."""

    doc_id: str = Field(..., min_length=1, max_length=256)
    content: str
    content_type: Literal["auto", "markdown", "text", "json", "html"] = "auto"
    filename: Optional[str] = None
    title: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedSection(BaseModel):
    """Logical section extracted from a document with heading breadcrumb."""

    heading_path: list[str] = Field(default_factory=list)
    text: str
    level: int = 0


class ParsedDocument(BaseModel):
    """Normalized document output produced by format-specific parsers."""

    doc_id: str
    title: str
    content_type: Literal["markdown", "text", "json", "html"]
    plain_text: str
    sections: list[ParsedSection] = Field(default_factory=list)
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Versioned metadata record stored for each indexed document."""

    doc_id: str
    collection: str
    title: str
    content_type: str
    content_hash: str
    version: int = 1
    chunk_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class Chunk(BaseModel):
    """Indexed text chunk with structural provenance and metadata."""

    chunk_id: str
    doc_id: str
    chunk_idx: int
    collection: str
    text: str
    title: str = ""
    heading_path: list[str] = Field(default_factory=list)
    start_char: int = 0
    end_char: int = 0
    token_count: int = 0
    content_hash: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetadataFilter(BaseModel):
    """Pre-filter criteria applied during lexical and dense retrieval."""

    tenant_id: Optional[str] = None
    source_type: Optional[str] = None
    tags: Optional[list[str]] = None
    doc_ids: Optional[list[str]] = None
    extra: dict[str, Any] = Field(default_factory=dict)

    def matches(self, metadata: dict[str, Any], doc_id: str) -> bool:
        """Return True if a chunk's metadata satisfies all filter constraints."""
        if self.doc_ids is not None and doc_id not in self.doc_ids:
            return False
        if self.tenant_id is not None and metadata.get("tenant_id") != self.tenant_id:
            return False
        if self.source_type is not None and metadata.get("source_type") != self.source_type:
            return False
        if self.tags:
            chunk_tags = metadata.get("tags", [])
            if isinstance(chunk_tags, str):
                chunk_tags = [chunk_tags]
            if not set(self.tags).issubset(set(chunk_tags)):
                return False
        for key, expected in self.extra.items():
            actual = metadata.get(key)
            if isinstance(expected, list):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
        return True


class RetrievalCandidate(BaseModel):
    """Ranked chunk candidate with full multi-stage scoring provenance."""

    chunk: Chunk
    bm25_rank: Optional[int] = None
    bm25_score: float = 0.0
    vector_rank: Optional[int] = None
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    matched_queries: list[str] = Field(default_factory=list)


class QueryPlan(BaseModel):
    """Output of query analysis, decomposition, and expansion."""

    original_query: str
    normalized_query: str
    sub_queries: list[str] = Field(default_factory=list)
    expanded_terms: list[str] = Field(default_factory=list)
    intent: str = "factual"


class CitationRef(BaseModel):
    """Resolved inline citation mapping back to a retrieved chunk."""

    citation_key: str
    doc_id: str
    chunk_idx: int
    title: str
    heading_path: list[str] = Field(default_factory=list)
    excerpt: str
    rerank_score: float = 0.0


class ClaimVerification(BaseModel):
    """Verification result for an individual atomic claim in a generated answer."""

    claim_text: str
    cited_keys: list[str] = Field(default_factory=list)
    valid_citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    entailment_score: float = 0.0
    supported: bool = False
    status: Literal["supported", "unsupported", "invalid_citation", "uncited"] = "unsupported"
    reason: str = ""


class VerificationReport(BaseModel):
    """Post-generation citation faithfulness and grounding report."""

    grounding_score: float = 0.0
    total_claims: int = 0
    supported_claims: int = 0
    unsupported_claims: int = 0
    invalid_citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: Optional[str] = None
    claims: list[ClaimVerification] = Field(default_factory=list)


class LatencyBreakdown(BaseModel):
    """Per-stage execution latency in milliseconds."""

    query_rewrite_ms: float = 0.0
    bm25_ms: float = 0.0
    vector_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    synthesis_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0


class IngestResult(BaseModel):
    """Result of ingesting a single document."""

    doc_id: str
    collection: str
    status: Literal["indexed", "updated", "skipped_unchanged", "skipped_duplicate"]
    version: int
    content_hash: str
    chunk_count: int
    duplicate_of: Optional[str] = None


class BatchIngestReport(BaseModel):
    """Aggregated report for batch document ingestion."""

    collection: str
    total: int = 0
    indexed: int = 0
    updated: int = 0
    skipped_unchanged: int = 0
    skipped_duplicate: int = 0
    errors: list[dict[str, str]] = Field(default_factory=list)
    results: list[IngestResult] = Field(default_factory=list)


class CollectionSummary(BaseModel):
    """Overview metrics for an indexed collection."""

    name: str
    document_count: int
    chunk_count: int
    embedding_dim: int


class QueryResponse(BaseModel):
    """End-to-end RAG query response payload."""

    collection: str
    query: str
    query_plan: QueryPlan
    answer: str
    abstained: bool = False
    citations: list[CitationRef] = Field(default_factory=list)
    retrieved_chunks: list[RetrievalCandidate] = Field(default_factory=list)
    verification: VerificationReport
    latency: LatencyBreakdown
