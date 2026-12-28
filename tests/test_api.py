"""End-to-end FastAPI microservice tests covering REST endpoints, S3 ingestion, and SSE streaming."""

from __future__ import annotations

import io
import json
import unittest
from typing import Any

from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine


class _StubS3:
    def list_objects_v2(self, Bucket: str, Prefix: str = "", **_: Any) -> dict[str, Any]:
        return {
            "Contents": [{"Key": f"{Prefix}s3_policy.md", "ETag": '"abc123"'}],
            "IsTruncated": False,
        }

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        return {
            "Body": io.BytesIO(
                b"# S3 Synced Policy\nAll audit logs are retained for 7 years in immutable WORM buckets."
            )
        }


class TestFastAPIMicroservice(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = HybridRAGEngine(settings=Settings())
        self.app = create_app(engine=self.engine, s3_client_factory=lambda: _StubS3())
        self.client = TestClient(self.app)

    def test_healthz_and_empty_collections(self) -> None:
        resp = self.client.get("/healthz")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["embedding_provider"], "hash")

        col_resp = self.client.get("/v1/collections")
        self.assertEqual(col_resp.status_code, 200)
        self.assertEqual(col_resp.json()["collections"], [])

    def test_single_ingest_retrieve_query_and_delete_lifecycle(self) -> None:
        # 1. Ingest single document
        ingest_resp = self.client.post(
            "/v1/collections/kb/documents",
            json={
                "doc_id": "rate_limit_doc",
                "content_type": "markdown",
                "content": (
                    "# Rate Limiting\n\n"
                    "## Enterprise Tier\n\n"
                    "Enterprise tier allows 6000 requests/min sustained and 1000 burst capacity. "
                    "Exceeded quotas return HTTP 429 with Retry-After header."
                ),
                "metadata": {"tenant_id": "acme", "source_type": "docs", "tags": ["api"]},
            },
        )
        self.assertEqual(ingest_resp.status_code, 200)
        self.assertEqual(ingest_resp.json()["status"], "indexed")
        self.assertEqual(ingest_resp.json()["version"], 1)

        # 2. Pure hybrid retrieve with metadata filter
        ret_resp = self.client.post(
            "/v1/collections/kb/retrieve",
            json={
                "query": "Enterprise burst capacity HTTP 429",
                "top_k": 3,
                "filter": {"tenant_id": "acme", "tags": ["api"]},
            },
        )
        self.assertEqual(ret_resp.status_code, 200)
        ret_data = ret_resp.json()
        self.assertGreaterEqual(len(ret_data["results"]), 1)
        top = ret_data["results"][0]
        self.assertEqual(top["chunk"]["doc_id"], "rate_limit_doc")
        self.assertIsNotNone(top["bm25_rank"])
        self.assertIsNotNone(top["vector_rank"])
        self.assertGreater(top["rrf_score"], 0.0)
        self.assertGreater(top["rerank_score"], 0.3)

        # 3. Full RAG query
        q_resp = self.client.post(
            "/v1/collections/kb/query",
            json={"query": "What is the Enterprise burst capacity?", "top_k": 3},
        )
        self.assertEqual(q_resp.status_code, 200)
        q_data = q_resp.json()
        self.assertFalse(q_data["abstained"])
        self.assertIn("1000", q_data["answer"])
        self.assertGreaterEqual(q_data["verification"]["grounding_score"], 0.9)
        self.assertEqual(len(q_data["citations"]), 1)

        # 4. Atomic delete removes document & chunks
        del_resp = self.client.delete("/v1/collections/kb/documents/rate_limit_doc")
        self.assertEqual(del_resp.status_code, 200)
        self.assertTrue(del_resp.json()["deleted"])

        # Deleting again returns 404
        del_again = self.client.delete("/v1/collections/kb/documents/rate_limit_doc")
        self.assertEqual(del_again.status_code, 404)

        # Retrieval after delete returns empty
        ret_after = self.client.post(
            "/v1/collections/kb/retrieve",
            json={"query": "Enterprise burst capacity"},
        )
        self.assertEqual(ret_after.json()["results"], [])

    def test_batch_ingest_dedup_report_and_s3_endpoint(self) -> None:
        batch_resp = self.client.post(
            "/v1/collections/corp/documents/batch",
            json={
                "documents": [
                    {
                        "doc_id": "doc_a",
                        "content": "# Policy A\nProduction rollbacks use Argo Rollouts undo.",
                        "metadata": {"tenant_id": "t1"},
                    },
                    {
                        "doc_id": "doc_a_dup",
                        "content": "# Policy A\nProduction rollbacks use Argo Rollouts undo.",
                        "metadata": {"tenant_id": "t1"},
                    },
                    {
                        "doc_id": "doc_b",
                        "content": "# Policy B\nPodDisruptionBudget sets minAvailable to 2.",
                        "metadata": {"tenant_id": "t2"},
                    },
                ]
            },
        )
        self.assertEqual(batch_resp.status_code, 200)
        report = batch_resp.json()
        self.assertEqual(report["indexed"], 2)
        self.assertEqual(report["skipped_duplicate"], 1)

        # Trigger S3 ingestion endpoint
        s3_resp = self.client.post(
            "/v1/collections/corp/ingest/s3",
            json={"bucket": "audit-bucket", "prefix": "compliance/", "tenant_id": "t1"},
        )
        self.assertEqual(s3_resp.status_code, 200)
        self.assertEqual(s3_resp.json()["indexed"], 1)

        col_resp = self.client.get("/v1/collections")
        self.assertEqual(col_resp.json()["collections"][0]["document_count"], 3)

    def test_sse_streaming_query_endpoint(self) -> None:
        self.client.post(
            "/v1/collections/stream_kb/documents",
            json={
                "doc_id": "k8s_doc",
                "content": (
                    "# Kubernetes Guide\n\n"
                    "## Graceful Shutdown\n\n"
                    "Set terminationGracePeriodSeconds to 45 seconds so Envoy drains SSE connections cleanly."
                ),
            },
        )

        with self.client.stream(
            "POST",
            "/v1/collections/stream_kb/query",
            json={
                "query": "What should terminationGracePeriodSeconds be set to?",
                "stream": True,
            },
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            self.assertIn("text/event-stream", resp.headers["content-type"])
            raw_stream = "".join(resp.iter_text())

        events: list[tuple[str, dict[str, Any]]] = []
        for block in raw_stream.strip().split("\n\n"):
            event_name = ""
            data_str = ""
            for line in block.splitlines():
                if line.startswith("event:"):
                    event_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data_str = line.split(":", 1)[1].strip()
            if event_name and data_str:
                events.append((event_name, json.loads(data_str)))

        event_names = [e[0] for e in events]
        self.assertEqual(event_names[0], "retrieval")
        self.assertIn("token", event_names)
        self.assertIn("verification", event_names)
        self.assertEqual(event_names[-1], "done")

        full_text = "".join(payload["delta"] for name, payload in events if name == "token")
        self.assertIn("45 seconds", full_text)
        verification_payload = [payload for name, payload in events if name == "verification"][0]
        self.assertFalse(verification_payload["abstained"])
        self.assertGreaterEqual(verification_payload["verification"]["grounding_score"], 0.9)

    def test_multi_collection_isolation_and_abstention_via_api(self) -> None:
        self.client.post(
            "/v1/collections/col_alpha/documents",
            json={
                "doc_id": "alpha_doc",
                "content": "# Alpha\nAlpha uses quantum-safe Kyber-768 keys.",
            },
        )
        self.client.post(
            "/v1/collections/col_beta/documents",
            json={
                "doc_id": "beta_doc",
                "content": "# Beta\nBeta uses Redis Lua scripts for rate limiting.",
            },
        )

        # Querying col_beta for Alpha's exclusive topic should abstain cleanly
        resp = self.client.post(
            "/v1/collections/col_beta/query",
            json={"query": "Does this system use Kyber-768 quantum keys?"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["abstained"])
        self.assertEqual(data["citations"], [])


if __name__ == "__main__":
    unittest.main()
