"""FastAPI application factory and REST/SSE endpoints for Hybrid RAG Engine."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from hybrid_rag.api.schemas import (
    BatchIngestReport,
    BatchIngestRequest,
    CollectionsListResponse,
    DeleteDocumentResponse,
    DocumentIngestRequest,
    HealthResponse,
    IngestResult,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    S3IngestRequest,
)
from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine

logger = logging.getLogger(__name__)


def create_app(
    *,
    engine: Optional[HybridRAGEngine] = None,
    settings: Optional[Settings] = None,
    s3_client_factory: Optional[Callable[[], Any]] = None,
) -> FastAPI:
    """Create a configured FastAPI app with dependency-injectable engine and S3 client."""
    cfg = settings or (engine.settings if engine is not None else Settings())
    rag_engine = engine or HybridRAGEngine(settings=cfg)

    if cfg.corpus_autoload_dir:
        corpus_path = Path(cfg.corpus_autoload_dir)
        if corpus_path.is_dir():
            rag_engine.ingest_directory(cfg.default_collection, corpus_path)

    api = FastAPI(
        title="Hybrid RAG Engine",
        description=(
            "Production Hybrid RAG Microservice combining Okapi BM25, Dense Vector Search, "
            "Reciprocal Rank Fusion (RRF), Cross-Encoder Reranking, Grounded Synthesis, "
            "and Post-Generation Citation Verification."
        ),
        version=cfg.app_version,
    )
    api.state.engine = rag_engine

    @api.get("/healthz", response_model=HealthResponse, tags=["system"])
    def healthz() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service=cfg.app_name,
            version=cfg.app_version,
            collections=len(rag_engine.list_collections()),
            embedding_provider=cfg.embedding_provider,
            synthesizer_provider=cfg.synthesizer_provider,
        )

    @api.get("/v1/collections", response_model=CollectionsListResponse, tags=["collections"])
    def list_collections() -> CollectionsListResponse:
        return CollectionsListResponse(collections=rag_engine.list_collections())

    @api.post(
        "/v1/collections/{collection}/documents",
        response_model=IngestResult,
        tags=["ingestion"],
    )
    def ingest_document(collection: str, payload: DocumentIngestRequest) -> IngestResult:
        try:
            return rag_engine.ingest_document(
                collection=collection,
                raw_doc=payload.to_raw_document(),
                chunker_strategy=payload.chunker,
                chunk_size=payload.chunk_size,
                chunk_overlap=payload.chunk_overlap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post(
        "/v1/collections/{collection}/documents/batch",
        response_model=BatchIngestReport,
        tags=["ingestion"],
    )
    def ingest_batch(collection: str, payload: BatchIngestRequest) -> BatchIngestReport:
        return rag_engine.ingest_batch(
            collection=collection,
            raw_docs=payload.documents,
            chunker_strategy=payload.chunker,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )

    @api.post(
        "/v1/collections/{collection}/ingest/s3",
        response_model=BatchIngestReport,
        tags=["ingestion"],
    )
    def ingest_s3(collection: str, payload: S3IngestRequest) -> BatchIngestReport:
        s3_client = s3_client_factory() if s3_client_factory is not None else None
        try:
            return rag_engine.ingest_s3(
                collection=collection,
                bucket=payload.bucket,
                prefix=payload.prefix,
                tenant_id=payload.tenant_id,
                tags=payload.tags,
                max_objects=payload.max_objects,
                s3_client=s3_client,
                chunker_strategy=payload.chunker,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"S3 ingestion failed: {exc}") from exc

    @api.delete(
        "/v1/collections/{collection}/documents/{doc_id}",
        response_model=DeleteDocumentResponse,
        tags=["ingestion"],
    )
    def delete_document(collection: str, doc_id: str) -> DeleteDocumentResponse:
        deleted = rag_engine.delete_document(collection, doc_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail=f"Document '{doc_id}' not found in collection '{collection}'.",
            )
        return DeleteDocumentResponse(collection=collection, doc_id=doc_id, deleted=True)

    @api.post(
        "/v1/collections/{collection}/retrieve",
        response_model=RetrieveResponse,
        tags=["retrieval"],
    )
    def retrieve_documents(collection: str, payload: RetrieveRequest) -> RetrieveResponse:
        plan, results, latency = rag_engine.retrieve(
            collection=collection,
            query=payload.query,
            top_k=payload.top_k,
            metadata_filter=payload.filter,
            alpha=payload.alpha,
            rrf_k=payload.rrf_k,
            expand_query=payload.expand_query,
            rerank=payload.rerank,
        )
        return RetrieveResponse(
            collection=collection,
            query=payload.query,
            query_plan=plan,
            results=results,
            latency=latency,
        )

    @api.post(
        "/v1/collections/{collection}/query",
        response_model=QueryResponse,
        tags=["rag"],
    )
    def query_collection(collection: str, payload: QueryRequest) -> Any:
        if payload.stream:
            def event_stream() -> Iterator[str]:
                for event_name, data in rag_engine.stream_query(
                    collection=collection,
                    query=payload.query,
                    top_k=payload.top_k,
                    metadata_filter=payload.filter,
                    alpha=payload.alpha,
                    rrf_k=payload.rrf_k,
                    expand_query=payload.expand_query,
                    rerank=payload.rerank,
                    min_confidence=payload.min_confidence,
                ):
                    yield f"event: {event_name}\ndata: {json.dumps(data)}\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        return rag_engine.query(
            collection=collection,
            query=payload.query,
            top_k=payload.top_k,
            metadata_filter=payload.filter,
            alpha=payload.alpha,
            rrf_k=payload.rrf_k,
            expand_query=payload.expand_query,
            rerank=payload.rerank,
            min_confidence=payload.min_confidence,
        )

    return api


app = create_app()
