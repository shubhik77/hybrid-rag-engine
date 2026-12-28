"""Unit tests for SQLite/JSON index snapshot persistence and mock AWS S3 loader."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from typing import Any

from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine
from hybrid_rag.models import RawDocument
from hybrid_rag.storage.persistence import JSONPersistence, SQLitePersistence


class _MockS3Client:
    """In-memory mock boto3 S3 client supporting paginated list_objects_v2 and get_object."""

    def __init__(self, objects: dict[str, dict[str, bytes]]) -> None:
        self._objects = objects

    def list_objects_v2(
        self,
        Bucket: str,
        Prefix: str = "",
        ContinuationToken: str | None = None,
    ) -> dict[str, Any]:
        bucket_objs = self._objects.get(Bucket, {})
        matching = sorted(k for k in bucket_objs if k.startswith(Prefix))
        # Simulate pagination of 2 objects per page
        start = int(ContinuationToken) if ContinuationToken else 0
        page = matching[start : start + 2]
        is_truncated = (start + 2) < len(matching)
        resp: dict[str, Any] = {
            "Contents": [{"Key": k, "ETag": f'"etag-{idx}"'} for idx, k in enumerate(page)],
            "IsTruncated": is_truncated,
        }
        if is_truncated:
            resp["NextContinuationToken"] = str(start + 2)
        return resp

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        data = self._objects[Bucket][Key]
        return {"Body": io.BytesIO(data), "Metadata": {"env": "prod"}}


class TestPersistenceAndS3Loader(unittest.TestCase):
    def test_sqlite_snapshot_save_and_reload_restores_hybrid_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "rag_index.sqlite"
            engine_1 = HybridRAGEngine(
                settings=Settings(),
                persistence=SQLitePersistence(db_path),
            )
            engine_1.ingest_document(
                "sec_docs",
                RawDocument(
                    doc_id="kms_policy",
                    content="# KMS Policy\nEnvelope encryption uses AES-256-GCM with 365-day CMK rotation.",
                    metadata={"tenant_id": "acme", "tags": ["security"]},
                ),
            )
            self.assertEqual(engine_1.list_collections()[0].document_count, 1)

            # Instantiate a brand new engine pointing at the same SQLite DB
            engine_2 = HybridRAGEngine(
                settings=Settings(),
                persistence=SQLitePersistence(db_path),
            )
            collections = engine_2.list_collections()
            self.assertEqual(len(collections), 1)
            self.assertEqual(collections[0].name, "sec_docs")
            self.assertEqual(collections[0].document_count, 1)

            res = engine_2.query("sec_docs", "How often are KMS keys rotated?")
            self.assertFalse(res.abstained)
            self.assertIn("365-day", res.answer)
            self.assertGreaterEqual(res.verification.grounding_score, 0.9)

    def test_json_snapshot_save_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            snap_path = Path(tmpdir) / "snapshot.json"
            engine_1 = HybridRAGEngine(
                settings=Settings(),
                persistence=JSONPersistence(snap_path),
            )
            engine_1.ingest_document(
                "ops",
                RawDocument(
                    doc_id="canary_doc",
                    content="# Canary\nArgo Rollouts shifts traffic at 5%, 25%, 50%, and 100%.",
                ),
            )

            engine_2 = HybridRAGEngine(
                settings=Settings(),
                persistence=JSONPersistence(snap_path),
            )
            _, hits, _ = engine_2.retrieve("ops", "Argo Rollouts traffic weights")
            self.assertTrue(hits)
            self.assertEqual(hits[0].chunk.doc_id, "canary_doc")

    def test_s3_prefix_loader_pagination_filtering_and_indexing(self) -> None:
        mock_s3 = _MockS3Client(
            {
                "acme-knowledge": {
                    "docs/runbooks/failover.md": b"# Failover\nPromote Postgres replica within 120 seconds.",
                    "docs/runbooks/alerts.json": b'{"title": "Alert Rules", "pagerduty_mtta": "5 minutes"}',
                    "docs/runbooks/overview.html": b"<html><title>Ops</title><body><p>HPA keeps 3 replicas minimum.</p></body></html>",
                    "docs/runbooks/ignore.png": b"\x89PNG\r\n",
                    "other/unrelated.md": b"# Unrelated\nShould not be loaded under docs/runbooks/.",
                }
            }
        )
        engine = HybridRAGEngine()
        report = engine.ingest_s3(
            "s3_ops",
            bucket="acme-knowledge",
            prefix="docs/runbooks/",
            tenant_id="acme",
            tags=["s3-sync"],
            s3_client=mock_s3,
        )
        # 3 supported files loaded across 2 paginated pages; .png and other/ excluded
        self.assertEqual(report.total, 3)
        self.assertEqual(report.indexed, 3)

        _, hits, _ = engine.retrieve("s3_ops", "Postgres replica failover 120 seconds")
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.metadata["source_type"], "s3")
        self.assertEqual(hits[0].chunk.metadata["s3_bucket"], "acme-knowledge")
        self.assertEqual(hits[0].chunk.metadata["tenant_id"], "acme")


if __name__ == "__main__":
    unittest.main()
