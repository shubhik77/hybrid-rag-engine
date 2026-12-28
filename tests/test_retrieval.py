"""Unit tests for BM25, dense vector store, metadata pre-filtering, RRF fusion, and reranking."""

from __future__ import annotations

import math
import unittest

from hybrid_rag.models import Chunk, MetadataFilter
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.fusion import ReciprocalRankFusion
from hybrid_rag.retrieval.reranker import HeuristicCrossEncoderReranker
from hybrid_rag.retrieval.vector_store import DenseVectorStore, HashProjectionEmbedder


def _make_chunk(
    doc_id: str,
    idx: int,
    text: str,
    *,
    tenant_id: str = "acme",
    source_type: str = "markdown",
    tags: list[str] | None = None,
    heading: list[str] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}:{idx}",
        doc_id=doc_id,
        chunk_idx=idx,
        collection="test",
        text=text,
        title=doc_id,
        heading_path=heading or [doc_id],
        metadata={
            "tenant_id": tenant_id,
            "source_type": source_type,
            "tags": tags or [],
        },
    )


class TestHybridRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            _make_chunk(
                "rate_limit",
                0,
                "Envoy gateway returns HTTP 429 Too Many Requests with X-RateLimit-Reset and Retry-After headers.",
                tenant_id="acme",
                tags=["api", "gateway"],
                heading=["API Rate Limiting", "HTTP 429 Headers"],
            ),
            _make_chunk(
                "privacy",
                0,
                "All Restricted PII data at rest is encrypted using AES-256-GCM managed by AWS KMS.",
                tenant_id="acme",
                tags=["security", "pii"],
                heading=["Data Privacy", "Encryption Standards"],
            ),
            _make_chunk(
                "incident",
                0,
                "SEV-1 production outages require a 5 minute MTTA via PagerDuty and 60 minute MTTR.",
                tenant_id="beta",
                source_type="s3",
                tags=["sre", "oncall"],
                heading=["Incident Response", "SEV-1 Targets"],
            ),
            _make_chunk(
                "billing",
                0,
                "Enterprise customers receive a 25% service credit if monthly uptime falls between 95.00% and 98.99%.",
                tenant_id="acme",
                tags=["billing", "sla"],
                heading=["Billing Policy", "Service Credits"],
            ),
        ]

    def test_bm25_exact_technical_term_retrieval(self) -> None:
        bm25 = BM25Index(k1=1.5, b=0.75)
        bm25.add_chunks(self.chunks)

        hits = bm25.search("AES-256-GCM AWS KMS", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0][0].chunk_id, "privacy:0")
        self.assertGreater(hits[0][1], 0.0)

        # Atomic removal removes document from search results
        removed = bm25.remove_document("privacy")
        self.assertEqual(removed, 1)
        hits_after = bm25.search("AES-256-GCM", top_k=3)
        self.assertEqual(hits_after, [])

    def test_hash_embedder_is_deterministic_and_unit_normalized(self) -> None:
        embedder = HashProjectionEmbedder(dim=256)
        v1 = embedder.embed_query("AES-256-GCM encryption at rest")
        v2 = embedder.embed_query("AES-256-GCM encryption at rest")
        self.assertEqual(len(v1), 256)
        self.assertEqual(v1, v2)
        norm = math.sqrt(sum(x * x for x in v1))
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_dense_vector_store_similarity_and_metadata_filtering(self) -> None:
        store = DenseVectorStore(embedder=HashProjectionEmbedder(dim=256))
        store.add_chunks(self.chunks)

        # Unfiltered search finds incident chunk for PagerDuty outage query
        hits = store.search("PagerDuty production outage response", top_k=3)
        self.assertEqual(hits[0][0].chunk_id, "incident:0")

        # Tenant pre-filtering isolates acme from beta
        acme_filter = MetadataFilter(tenant_id="acme")
        filtered = store.search("PagerDuty production outage response", top_k=5, metadata_filter=acme_filter)
        self.assertTrue(all(ch.metadata.get("tenant_id") == "acme" for ch, _ in filtered))
        self.assertNotIn("incident:0", [ch.chunk_id for ch, _ in filtered])

        # Tag & source_type pre-filtering
        s3_filter = MetadataFilter(source_type="s3", tags=["sre"])
        s3_hits = store.search("SEV-1 MTTA", top_k=5, metadata_filter=s3_filter)
        self.assertEqual(len(s3_hits), 1)
        self.assertEqual(s3_hits[0][0].chunk_id, "incident:0")

    def test_rrf_fusion_combines_bm25_and_vector_with_provenance(self) -> None:
        bm25_list = [(self.chunks[0], 8.2), (self.chunks[1], 4.1)]
        vec_list = [(self.chunks[1], 0.85), (self.chunks[2], 0.62)]

        rrf = ReciprocalRankFusion(k=60, alpha=0.5)
        fused = rrf.fuse(bm25_list, vec_list, top_k=5)

        # privacy:0 appeared in both lists (rank 2 in BM25, rank 1 in Vector) -> highest RRF score
        self.assertEqual(fused[0].chunk.chunk_id, "privacy:0")
        self.assertEqual(fused[0].bm25_rank, 2)
        self.assertEqual(fused[0].vector_rank, 1)
        expected_rrf = round(0.5 / (60 + 2) + 0.5 / (60 + 1), 6)
        self.assertAlmostEqual(fused[0].rrf_score, expected_rrf, places=6)

        # Single-list candidates preserve None for the missing rank
        by_id = {c.chunk.chunk_id: c for c in fused}
        self.assertEqual(by_id["rate_limit:0"].bm25_rank, 1)
        self.assertIsNone(by_id["rate_limit:0"].vector_rank)
        self.assertIsNone(by_id["incident:0"].bm25_rank)
        self.assertEqual(by_id["incident:0"].vector_rank, 2)

    def test_heuristic_reranker_promotes_high_proximity_and_gates_irrelevant(self) -> None:
        bm25 = BM25Index()
        vec = DenseVectorStore(embedder=HashProjectionEmbedder(dim=256))
        bm25.add_chunks(self.chunks)
        vec.add_chunks(self.chunks)
        rrf = ReciprocalRankFusion(k=60, alpha=0.5)
        reranker = HeuristicCrossEncoderReranker()

        query = "HTTP 429 Retry-After headers"
        fused = rrf.fuse(bm25.search(query, top_k=4), vec.search(query, top_k=4), top_k=4)
        reranked = reranker.rerank(query, fused, top_n=4)
        self.assertEqual(reranked[0].chunk.chunk_id, "rate_limit:0")
        self.assertGreater(reranked[0].rerank_score, 0.5)

        # Out-of-domain query scores very low for abstention safety
        ood_query = "banana smoothie recipe ingredients"
        fused_ood = rrf.fuse(bm25.search(ood_query, top_k=4), vec.search(ood_query, top_k=4), top_k=4)
        reranked_ood = reranker.rerank(ood_query, fused_ood, top_n=4)
        self.assertLess(reranked_ood[0].rerank_score, 0.20)

    def test_cohere_http_reranker_and_bedrock_embedder_adapters(self) -> None:
        import io
        import json
        import httpx
        from hybrid_rag.retrieval.reranker import HttpCohereReranker
        from hybrid_rag.retrieval.vector_store import BedrockEmbedder

        # Mock HTTP transport for Cohere reranker
        def _handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.94},
                        {"index": 0, "relevance_score": 0.42},
                    ]
                },
            )

        mock_http = httpx.Client(transport=httpx.MockTransport(_handler))
        cohere = HttpCohereReranker(api_key="test-key", http_client=mock_http)
        rrf = ReciprocalRankFusion(k=60, alpha=0.5)
        fused = rrf.fuse([(self.chunks[0], 3.0), (self.chunks[1], 2.5)], [], top_k=2)
        reranked = cohere.rerank("AES-256-GCM encryption", fused, top_n=2)
        self.assertEqual(reranked[0].chunk.chunk_id, "privacy:0")
        self.assertAlmostEqual(reranked[0].rerank_score, 0.94, places=4)

        # Mock boto3 bedrock-runtime client for BedrockEmbedder
        class _StubBedrock:
            def invoke_model(self, **_: object) -> dict[str, object]:
                return {"body": io.BytesIO(json.dumps({"embedding": [3.0, 4.0, 0.0, 0.0]}).encode())}

        bedrock = BedrockEmbedder(dim=4, bedrock_client=_StubBedrock())
        vec = bedrock.embed_query("test")
        self.assertAlmostEqual(vec[0], 0.6, places=5)
        self.assertAlmostEqual(vec[1], 0.8, places=5)


if __name__ == "__main__":
    unittest.main()
