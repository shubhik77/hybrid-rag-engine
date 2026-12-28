"""HTTP request and response schemas for the FastAPI RAG microservice."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from hybrid_rag.models import (
    BatchIngestReport,
    CollectionSummary,
    IngestResult,
    LatencyBreakdown,
    MetadataFilter,
    QueryPlan,
    QueryResponse,
    RawDocument,
    RetrievalCandidate,
)


class DocumentIngestRequest(BaseModel):
    """Single-document ingestion payload."""

    doc_id: str = Field(..., min_length=1, max_length=256)
    content: str = Field(..., min_length=1)
    content_type: Literal["auto", "markdown", "text", "json", "html"] = "auto"
    filename: Optional[str] = None
    title: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunker: Optional[Literal["recursive", "semantic"]] = None
    chunk_size: Optional[int] = Field(default=None, ge=100, le=8000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=2000)

    def to_raw_document(self) -> RawDocument:
        return RawDocument(
            doc_id=self.doc_id,
            content=self.content,
            content_type=self.content_type,
            filename=self.filename,
            title=self.title,
            metadata=self.metadata,
        )


class BatchIngestRequest(BaseModel):
    """Batch document ingestion payload."""

    documents: list[RawDocument] = Field(..., min_length=1)
    chunker: Optional[Literal["recursive", "semantic"]] = None
    chunk_size: Optional[int] = Field(default=None, ge=100, le=8000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=2000)


class S3IngestRequest(BaseModel):
    """Trigger ingestion from an AWS S3 bucket and key prefix."""

    bucket: str = Field(..., min_length=1)
    prefix: str = ""
    tenant_id: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    max_objects: int = Field(default=500, ge=1, le=5000)
    chunker: Optional[Literal["recursive", "semantic"]] = None


class RetrieveRequest(BaseModel):
    """Pure hybrid retrieval request."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    filter: Optional[MetadataFilter] = None
    alpha: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rrf_k: Optional[int] = Field(default=None, ge=1, le=500)
    expand_query: bool = True
    rerank: bool = True


class RetrieveResponse(BaseModel):
    """Pure hybrid retrieval response with full score provenance."""

    collection: str
    query: str
    query_plan: QueryPlan
    results: list[RetrievalCandidate]
    latency: LatencyBreakdown


class QueryRequest(BaseModel):
    """End-to-end RAG query request with optional SSE streaming."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    filter: Optional[MetadataFilter] = None
    alpha: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rrf_k: Optional[int] = Field(default=None, ge=1, le=500)
    expand_query: bool = True
    rerank: bool = True
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stream: bool = False


class DeleteDocumentResponse(BaseModel):
    collection: str
    doc_id: str
    deleted: bool


class CollectionsListResponse(BaseModel):
    collections: list[CollectionSummary]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    version: str
    collections: int
    embedding_provider: str
    synthesizer_provider: str


__all__ = [
    "BatchIngestReport",
    "BatchIngestRequest",
    "CollectionsListResponse",
    "DeleteDocumentResponse",
    "DocumentIngestRequest",
    "HealthResponse",
    "IngestResult",
    "QueryRequest",
    "QueryResponse",
    "RetrieveRequest",
    "RetrieveResponse",
    "S3IngestRequest",
]
