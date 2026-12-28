"""Core HybridRAGEngine orchestrating ingestion, hybrid retrieval, generation, and persistence."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

from hybrid_rag.config import Settings
from hybrid_rag.generation.query_rewriter import QueryAnalyzerExpander
from hybrid_rag.generation.synthesizer import BaseSynthesizer, build_synthesizer
from hybrid_rag.generation.verifier import CitationVerifier
from hybrid_rag.ingestion.chunkers import build_chunker
from hybrid_rag.ingestion.loaders import LocalDirectoryLoader, S3PrefixLoader
from hybrid_rag.ingestion.parsers import DocumentParser, compute_content_hash
from hybrid_rag.models import (
    BatchIngestReport,
    Chunk,
    CollectionSummary,
    DocumentRecord,
    IngestResult,
    LatencyBreakdown,
    MetadataFilter,
    QueryPlan,
    QueryResponse,
    RawDocument,
    RetrievalCandidate,
    utc_now,
)
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.fusion import ReciprocalRankFusion
from hybrid_rag.retrieval.reranker import BaseReranker, build_reranker
from hybrid_rag.retrieval.vector_store import BaseEmbedder, DenseVectorStore, build_embedder
from hybrid_rag.storage.persistence import (
    BasePersistence,
    CollectionSnapshot,
    JSONPersistence,
    SQLitePersistence,
)


@dataclass
class _CollectionState:
    """In-memory state for a single named collection."""

    name: str
    bm25: BM25Index
    vector_store: DenseVectorStore
    documents: dict[str, DocumentRecord] = field(default_factory=dict)
    hash_to_doc_id: dict[str, str] = field(default_factory=dict)
    chunks_by_id: dict[str, Chunk] = field(default_factory=dict)


class HybridRAGEngine:
    """Production Hybrid RAG Engine coordinating ingestion, retrieval, synthesis, and verification."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        embedder: Optional[BaseEmbedder] = None,
        reranker: Optional[BaseReranker] = None,
        synthesizer: Optional[BaseSynthesizer] = None,
        query_rewriter: Optional[QueryAnalyzerExpander] = None,
        verifier: Optional[CitationVerifier] = None,
        persistence: Optional[BasePersistence] = None,
    ) -> None:
        self.settings = settings or Settings()
        self.parser = DocumentParser()
        self.embedder = embedder or build_embedder(self.settings)
        self.reranker = reranker or build_reranker(self.settings)
        self.synthesizer = synthesizer or build_synthesizer(self.settings)
        self.query_rewriter = query_rewriter or QueryAnalyzerExpander()
        self.verifier = verifier or CitationVerifier(
            embedder=self.embedder,
            min_claim_entailment=self.settings.min_claim_entailment,
            min_confidence_threshold=self.settings.min_confidence_threshold,
        )
        self.fusion = ReciprocalRankFusion(k=self.settings.rrf_k, alpha=self.settings.rrf_alpha)
        self.persistence = persistence or self._build_persistence(self.settings)

        self._lock = threading.RLock()
        self._collections: dict[str, _CollectionState] = {}

        if self.persistence is not None:
            self.reload_from_persistence()

    @staticmethod
    def _build_persistence(settings: Settings) -> Optional[BasePersistence]:
        if settings.storage_backend == "sqlite" and settings.storage_path:
            return SQLitePersistence(settings.storage_path)
        if settings.storage_backend == "json" and settings.storage_path:
            return JSONPersistence(settings.storage_path)
        return None

    def _get_or_create_collection(self, collection: str) -> _CollectionState:
        if collection not in self._collections:
            self._collections[collection] = _CollectionState(
                name=collection,
                bm25=BM25Index(k1=self.settings.bm25_k1, b=self.settings.bm25_b),
                vector_store=DenseVectorStore(embedder=self.embedder),
            )
        return self._collections[collection]

    def _snapshot_collection(self, state: _CollectionState) -> CollectionSnapshot:
        vectors: dict[str, list[float]] = {}
        for chunk_id in state.chunks_by_id:
            vec = state.vector_store.get_vector(chunk_id)
            if vec is not None:
                vectors[chunk_id] = vec
        return CollectionSnapshot(
            name=state.name,
            documents=list(state.documents.values()),
            chunks=list(state.chunks_by_id.values()),
            vectors=vectors,
        )

    def save_snapshot(self, collection: Optional[str] = None) -> None:
        """Persist one or all collections to the configured persistence backend."""
        if self.persistence is None:
            return
        with self._lock:
            targets = (
                [self._collections[collection]]
                if collection is not None and collection in self._collections
                else list(self._collections.values())
            )
            for state in targets:
                self.persistence.save_collection(self._snapshot_collection(state))

    def reload_from_persistence(self) -> int:
        """Reload all collections and rebuild BM25 + Vector indices from storage."""
        if self.persistence is None:
            return 0
        snapshots = self.persistence.load_all()
        with self._lock:
            self._collections.clear()
            for name, snap in snapshots.items():
                state = self._get_or_create_collection(name)
                for doc in snap.documents:
                    state.documents[doc.doc_id] = doc
                    state.hash_to_doc_id[doc.content_hash] = doc.doc_id
                if snap.chunks:
                    state.bm25.add_chunks(snap.chunks)
                    vectors = [snap.vectors.get(c.chunk_id) for c in snap.chunks]
                    if all(v is not None and len(v) > 0 for v in vectors):
                        state.vector_store.add_chunks(snap.chunks, vectors=vectors)  # type: ignore[arg-type]
                    else:
                        state.vector_store.add_chunks(snap.chunks)
                    for chunk in snap.chunks:
                        state.chunks_by_id[chunk.chunk_id] = chunk
        return len(snapshots)

    def ingest_document(
        self,
        collection: str,
        raw_doc: RawDocument,
        *,
        chunker_strategy: Optional[Literal["recursive", "semantic"]] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        persist: bool = True,
    ) -> IngestResult:
        """Parse, deduplicate, version, chunk, and atomically index a single document."""
        content_hash = compute_content_hash(raw_doc.content)

        with self._lock:
            state = self._get_or_create_collection(collection)
            existing = state.documents.get(raw_doc.doc_id)

            # Idempotent re-ingestion: identical doc_id & content_hash -> no-op
            if existing is not None and existing.content_hash == content_hash:
                return IngestResult(
                    doc_id=raw_doc.doc_id,
                    collection=collection,
                    status="skipped_unchanged",
                    version=existing.version,
                    content_hash=content_hash,
                    chunk_count=existing.chunk_count,
                )

            # Cross-document SHA-256 deduplication
            if self.settings.deduplicate_by_hash and content_hash in state.hash_to_doc_id:
                dup_doc_id = state.hash_to_doc_id[content_hash]
                if dup_doc_id != raw_doc.doc_id and dup_doc_id in state.documents:
                    dup_record = state.documents[dup_doc_id]
                    return IngestResult(
                        doc_id=raw_doc.doc_id,
                        collection=collection,
                        status="skipped_duplicate",
                        version=dup_record.version,
                        content_hash=content_hash,
                        chunk_count=0,
                        duplicate_of=dup_doc_id,
                    )

            parsed = self.parser.parse(raw_doc)
            chunker = build_chunker(
                strategy=chunker_strategy or self.settings.default_chunker,
                chunk_size=chunk_size or self.settings.chunk_size,
                chunk_overlap=chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap,
            )
            chunks = chunker.chunk(parsed, collection=collection)
            # Compute embeddings before mutating indices so failures leave prior state intact
            vectors = self.embedder.embed_texts([c.text for c in chunks]) if chunks else []

            now = utc_now()
            if existing is not None:
                # Atomic replacement of stale chunks & old content hash
                state.hash_to_doc_id.pop(existing.content_hash, None)
                state.bm25.remove_document(raw_doc.doc_id)
                state.vector_store.remove_document(raw_doc.doc_id)
                for cid in [k for k, ch in state.chunks_by_id.items() if ch.doc_id == raw_doc.doc_id]:
                    del state.chunks_by_id[cid]
                version = existing.version + 1
                created_at = existing.created_at
                status: Literal["indexed", "updated"] = "updated"
            else:
                version = 1
                created_at = now
                status = "indexed"

            if chunks:
                state.bm25.add_chunks(chunks)
                state.vector_store.add_chunks(chunks, vectors=vectors)
                for chunk in chunks:
                    state.chunks_by_id[chunk.chunk_id] = chunk

            record = DocumentRecord(
                doc_id=raw_doc.doc_id,
                collection=collection,
                title=parsed.title,
                content_type=parsed.content_type,
                content_hash=content_hash,
                version=version,
                chunk_count=len(chunks),
                metadata=parsed.metadata,
                created_at=created_at,
                updated_at=now,
            )
            state.documents[raw_doc.doc_id] = record
            state.hash_to_doc_id[content_hash] = raw_doc.doc_id

            if persist and self.persistence is not None:
                self.persistence.save_collection(self._snapshot_collection(state))

            return IngestResult(
                doc_id=raw_doc.doc_id,
                collection=collection,
                status=status,
                version=version,
                content_hash=content_hash,
                chunk_count=len(chunks),
            )

    def ingest_batch(
        self,
        collection: str,
        raw_docs: list[RawDocument],
        *,
        chunker_strategy: Optional[Literal["recursive", "semantic"]] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> BatchIngestReport:
        """Ingest a batch of documents and produce a deduplication & versioning summary."""
        report = BatchIngestReport(collection=collection, total=len(raw_docs))
        for doc in raw_docs:
            try:
                res = self.ingest_document(
                    collection,
                    doc,
                    chunker_strategy=chunker_strategy,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    persist=False,
                )
                report.results.append(res)
                if res.status == "indexed":
                    report.indexed += 1
                elif res.status == "updated":
                    report.updated += 1
                elif res.status == "skipped_unchanged":
                    report.skipped_unchanged += 1
                elif res.status == "skipped_duplicate":
                    report.skipped_duplicate += 1
            except Exception as exc:  # pragma: no cover - defensive batch isolation
                report.errors.append({"doc_id": doc.doc_id, "error": str(exc)})

        if self.persistence is not None and collection in self._collections:
            self.save_snapshot(collection)
        return report

    def ingest_directory(
        self,
        collection: str,
        directory: str | Path,
        *,
        tenant_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        chunker_strategy: Optional[Literal["recursive", "semantic"]] = None,
    ) -> BatchIngestReport:
        """Load all supported documents from a local directory and ingest them."""
        loader = LocalDirectoryLoader(tenant_id=tenant_id, default_tags=tags)
        docs = loader.load(directory)
        return self.ingest_batch(collection, docs, chunker_strategy=chunker_strategy)

    def ingest_s3(
        self,
        collection: str,
        bucket: str,
        prefix: str = "",
        *,
        tenant_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        max_objects: int = 500,
        s3_client: Any | None = None,
        chunker_strategy: Optional[Literal["recursive", "semantic"]] = None,
    ) -> BatchIngestReport:
        """Load objects from an S3 bucket/prefix and ingest them into ``collection``."""
        loader = S3PrefixLoader(s3_client=s3_client, region_name=self.settings.aws_region)
        docs = loader.load(
            bucket=bucket,
            prefix=prefix,
            tenant_id=tenant_id,
            tags=tags,
            max_objects=max_objects,
        )
        return self.ingest_batch(collection, docs, chunker_strategy=chunker_strategy)

    def delete_document(self, collection: str, doc_id: str) -> bool:
        """Atomically remove a document and all of its indexed chunks from a collection."""
        with self._lock:
            state = self._collections.get(collection)
            if state is None or doc_id not in state.documents:
                return False
            record = state.documents.pop(doc_id)
            if state.hash_to_doc_id.get(record.content_hash) == doc_id:
                del state.hash_to_doc_id[record.content_hash]
            state.bm25.remove_document(doc_id)
            state.vector_store.remove_document(doc_id)
            for cid in [k for k, ch in state.chunks_by_id.items() if ch.doc_id == doc_id]:
                del state.chunks_by_id[cid]
            if self.persistence is not None:
                self.persistence.save_collection(self._snapshot_collection(state))
            return True

    def list_collections(self) -> list[CollectionSummary]:
        """Return summary statistics for all indexed collections."""
        with self._lock:
            return [
                CollectionSummary(
                    name=name,
                    document_count=len(state.documents),
                    chunk_count=len(state.chunks_by_id),
                    embedding_dim=state.vector_store.dimension,
                )
                for name, state in sorted(self._collections.items())
            ]

    def get_document(self, collection: str, doc_id: str) -> Optional[DocumentRecord]:
        with self._lock:
            state = self._collections.get(collection)
            return state.documents.get(doc_id) if state else None

    def retrieve(
        self,
        collection: str,
        query: str,
        *,
        top_k: Optional[int] = None,
        metadata_filter: Optional[MetadataFilter] = None,
        alpha: Optional[float] = None,
        rrf_k: Optional[int] = None,
        expand_query: bool = True,
        rerank: bool = True,
    ) -> tuple[QueryPlan, list[RetrievalCandidate], LatencyBreakdown]:
        """Execute query rewriting, hybrid BM25 + Vector search, RRF fusion, and reranking."""
        t0 = time.perf_counter()
        eff_top_k = top_k or self.settings.default_top_k
        latency = LatencyBreakdown()

        t_rewrite = time.perf_counter()
        plan = self.query_rewriter.analyze(query, expand=expand_query)
        latency.query_rewrite_ms = round((time.perf_counter() - t_rewrite) * 1000, 3)

        with self._lock:
            state = self._collections.get(collection)
            if state is None or not state.chunks_by_id:
                latency.total_ms = round((time.perf_counter() - t0) * 1000, 3)
                return plan, [], latency

            candidate_pool = max(eff_top_k * 4, 20)
            per_query_fused: list[list[RetrievalCandidate]] = []

            for sub_q in plan.sub_queries:
                t_bm25 = time.perf_counter()
                bm25_hits = state.bm25.search(sub_q, top_k=candidate_pool, metadata_filter=metadata_filter)
                latency.bm25_ms += (time.perf_counter() - t_bm25) * 1000

                t_vec = time.perf_counter()
                vec_hits = state.vector_store.search(sub_q, top_k=candidate_pool, metadata_filter=metadata_filter)
                latency.vector_ms += (time.perf_counter() - t_vec) * 1000

                t_fuse = time.perf_counter()
                fused = self.fusion.fuse(
                    bm25_hits,
                    vec_hits,
                    top_k=candidate_pool,
                    alpha=alpha,
                    k=rrf_k,
                    query_label=sub_q,
                )
                latency.fusion_ms += (time.perf_counter() - t_fuse) * 1000
                per_query_fused.append(fused)

            t_merge = time.perf_counter()
            if len(per_query_fused) == 1:
                merged = per_query_fused[0][:candidate_pool]
            else:
                merged = self.fusion.merge_multi_query(per_query_fused, top_k=candidate_pool)
            latency.fusion_ms += (time.perf_counter() - t_merge) * 1000

        latency.bm25_ms = round(latency.bm25_ms, 3)
        latency.vector_ms = round(latency.vector_ms, 3)
        latency.fusion_ms = round(latency.fusion_ms, 3)

        t_rerank = time.perf_counter()
        if rerank and merged:
            final_candidates = self.reranker.rerank(query, merged, top_n=eff_top_k)
        else:
            final_candidates = merged[:eff_top_k]
        latency.rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 3)
        latency.total_ms = round((time.perf_counter() - t0) * 1000, 3)
        return plan, final_candidates, latency

    def query(
        self,
        collection: str,
        query: str,
        *,
        top_k: Optional[int] = None,
        metadata_filter: Optional[MetadataFilter] = None,
        alpha: Optional[float] = None,
        rrf_k: Optional[int] = None,
        expand_query: bool = True,
        rerank: bool = True,
        min_confidence: Optional[float] = None,
    ) -> QueryResponse:
        """Run full RAG pipeline: rewrite -> hybrid retrieve -> rerank -> synthesize -> verify."""
        t0 = time.perf_counter()
        plan, candidates, latency = self.retrieve(
            collection,
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
            alpha=alpha,
            rrf_k=rrf_k,
            expand_query=expand_query,
            rerank=rerank,
        )

        abstain, reason = (
            self.verifier.should_abstain(candidates, min_confidence=min_confidence)
            if self.settings.abstain_on_low_confidence
            else (False, None)
        )

        if abstain:
            answer = (
                "I cannot answer this question reliably because the indexed documents do not "
                f"contain sufficient supporting evidence. ({reason})"
            )
            t_ver = time.perf_counter()
            verification = self.verifier.verify(
                answer,
                candidates,
                abstained=True,
                abstention_reason=reason,
            )
            latency.verification_ms = round((time.perf_counter() - t_ver) * 1000, 3)
            latency.total_ms = round((time.perf_counter() - t0) * 1000, 3)
            return QueryResponse(
                collection=collection,
                query=query,
                query_plan=plan,
                answer=answer,
                abstained=True,
                citations=[],
                retrieved_chunks=candidates,
                verification=verification,
                latency=latency,
            )

        t_syn = time.perf_counter()
        answer = self.synthesizer.synthesize(query, candidates, query_plan=plan)
        latency.synthesis_ms = round((time.perf_counter() - t_syn) * 1000, 3)

        t_ver = time.perf_counter()
        verification = self.verifier.verify(answer, candidates)
        citations = self.verifier.resolve_citations(answer, candidates)
        latency.verification_ms = round((time.perf_counter() - t_ver) * 1000, 3)
        latency.total_ms = round((time.perf_counter() - t0) * 1000, 3)

        return QueryResponse(
            collection=collection,
            query=query,
            query_plan=plan,
            answer=answer,
            abstained=verification.abstained,
            citations=citations,
            retrieved_chunks=candidates,
            verification=verification,
            latency=latency,
        )

    def stream_query(
        self,
        collection: str,
        query: str,
        *,
        top_k: Optional[int] = None,
        metadata_filter: Optional[MetadataFilter] = None,
        alpha: Optional[float] = None,
        rrf_k: Optional[int] = None,
        expand_query: bool = True,
        rerank: bool = True,
        min_confidence: Optional[float] = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Stream structured RAG events (retrieval -> tokens -> verification -> done)."""
        t0 = time.perf_counter()
        plan, candidates, latency = self.retrieve(
            collection,
            query,
            top_k=top_k,
            metadata_filter=metadata_filter,
            alpha=alpha,
            rrf_k=rrf_k,
            expand_query=expand_query,
            rerank=rerank,
        )

        yield (
            "retrieval",
            {
                "collection": collection,
                "query_plan": plan.model_dump(mode="json"),
                "retrieved_chunks": [c.model_dump(mode="json") for c in candidates],
            },
        )

        abstain, reason = (
            self.verifier.should_abstain(candidates, min_confidence=min_confidence)
            if self.settings.abstain_on_low_confidence
            else (False, None)
        )

        if abstain:
            answer = (
                "I cannot answer this question reliably because the indexed documents do not "
                f"contain sufficient supporting evidence. ({reason})"
            )
            yield ("token", {"delta": answer})
            t_ver = time.perf_counter()
            verification = self.verifier.verify(answer, candidates, abstained=True, abstention_reason=reason)
            latency.verification_ms = round((time.perf_counter() - t_ver) * 1000, 3)
            latency.total_ms = round((time.perf_counter() - t0) * 1000, 3)
            yield (
                "verification",
                {
                    "abstained": True,
                    "citations": [],
                    "verification": verification.model_dump(mode="json"),
                    "latency": latency.model_dump(mode="json"),
                },
            )
            yield ("done", {"status": "abstained"})
            return

        t_syn = time.perf_counter()
        parts: list[str] = []
        for token in self.synthesizer.stream_synthesize(query, candidates, query_plan=plan):
            parts.append(token)
            yield ("token", {"delta": token})
        answer = "".join(parts)
        latency.synthesis_ms = round((time.perf_counter() - t_syn) * 1000, 3)

        t_ver = time.perf_counter()
        verification = self.verifier.verify(answer, candidates)
        citations = self.verifier.resolve_citations(answer, candidates)
        latency.verification_ms = round((time.perf_counter() - t_ver) * 1000, 3)
        latency.total_ms = round((time.perf_counter() - t0) * 1000, 3)

        yield (
            "verification",
            {
                "abstained": verification.abstained,
                "citations": [c.model_dump(mode="json") for c in citations],
                "verification": verification.model_dump(mode="json"),
                "latency": latency.model_dump(mode="json"),
            },
        )
        yield ("done", {"status": "completed"})
