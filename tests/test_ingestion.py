"""Unit tests for multi-format parsers, recursive/semantic chunkers, dedup, and versioning."""

from __future__ import annotations

import json
import unittest

from hybrid_rag.engine import HybridRAGEngine
from hybrid_rag.ingestion.chunkers import RecursiveStructureChunker, SentenceSemanticChunker
from hybrid_rag.ingestion.parsers import DocumentParser
from hybrid_rag.models import RawDocument


class TestIngestionPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = DocumentParser()

    def test_markdown_parser_preserves_heading_breadcrumbs(self) -> None:
        md = (
            "# Platform Guide\n\n"
            "Intro paragraph.\n\n"
            "## Networking\n\n"
            "### Rate Limits\n\n"
            "Enterprise tier permits 6000 requests/min.\n\n"
            "## Security\n\n"
            "All data uses AES-256-GCM."
        )
        parsed = self.parser.parse(RawDocument(doc_id="guide", content=md, content_type="markdown"))
        self.assertEqual(parsed.title, "Platform Guide")
        self.assertEqual(parsed.content_type, "markdown")
        paths = [s.heading_path for s in parsed.sections]
        self.assertIn(["Platform Guide", "Networking", "Rate Limits"], paths)
        self.assertIn(["Platform Guide", "Security"], paths)

    def test_html_parser_strips_scripts_styles_and_extracts_title(self) -> None:
        html = """<!DOCTYPE html>
        <html>
          <head>
            <title>Security Architecture</title>
            <style>body { color: red; }</style>
            <script>console.log("secret_script_token");</script>
          </head>
          <body>
            <h1>Encryption Policy</h1>
            <p>All S3 objects use <strong>AES-256-GCM</strong> envelope encryption.</p>
            <h2>Key Rotation</h2>
            <p>KMS keys rotate automatically every 365 days.</p>
          </body>
        </html>"""
        parsed = self.parser.parse(RawDocument(doc_id="sec_html", content=html, filename="security.html"))
        self.assertEqual(parsed.content_type, "html")
        self.assertEqual(parsed.title, "Security Architecture")
        self.assertNotIn("secret_script_token", parsed.plain_text)
        self.assertNotIn("color: red", parsed.plain_text)
        self.assertIn("AES-256-GCM", parsed.plain_text)
        self.assertTrue(any("Key Rotation" in s.heading_path for s in parsed.sections))

    def test_json_parser_flattens_nested_objects_and_extracts_title(self) -> None:
        payload = {
            "title": "Service Quota Spec",
            "tiers": {
                "enterprise": {"rpm": 6000, "burst": 1000},
                "pro": {"rpm": 600, "burst": 120},
            },
            "tags": ["api", "gateway"],
        }
        parsed = self.parser.parse(
            RawDocument(doc_id="quotas", content=json.dumps(payload), filename="quotas.json")
        )
        self.assertEqual(parsed.content_type, "json")
        self.assertEqual(parsed.title, "Service Quota Spec")
        self.assertIn("tiers.enterprise.rpm: 6000", parsed.plain_text)
        self.assertIn("tags: api, gateway", parsed.plain_text)

    def test_recursive_chunker_overlap_and_heading_metadata(self) -> None:
        long_section = "\n\n".join(
            f"Paragraph {i}: Production pods must expose readiness probes and graceful termination hooks."
            for i in range(1, 10)
        )
        md = f"# Deployment Guide\n\n## Probes\n\n{long_section}"
        parsed = self.parser.parse(RawDocument(doc_id="deploy", content=md, content_type="markdown"))
        chunker = RecursiveStructureChunker(chunk_size=260, chunk_overlap=70)
        chunks = chunker.chunk(parsed, collection="ops")

        self.assertGreaterEqual(len(chunks), 3)
        for idx, ch in enumerate(chunks):
            self.assertEqual(ch.chunk_id, f"deploy:{idx}")
            self.assertEqual(ch.heading_path, ["Deployment Guide", "Probes"])
            self.assertTrue(ch.text.startswith("[Deployment Guide > Probes]"))

        # Verify consecutive chunks share overlapping content
        body_0 = chunks[0].text.split("\n", 1)[1]
        body_1 = chunks[1].text.split("\n", 1)[1]
        overlap_words = set(body_0.split()) & set(body_1.split())
        self.assertGreaterEqual(len(overlap_words), 5)

    def test_sentence_semantic_chunker_splits_on_topic_shift(self) -> None:
        text = (
            "Token bucket rate limiting controls short bursts using atomic Redis Lua scripts. "
            "Redis Lua scripts prevent race conditions during concurrent token decrements. "
            "Each API key has a burst capacity and sustained refill rate in Redis. "
            "GDPR Article 17 guarantees customer right to erasure within 30 calendar days. "
            "GDPR erasure workflows purge customer records and database backups after the retention window."
        )
        parsed = self.parser.parse(RawDocument(doc_id="mixed", content=text, content_type="text"))
        chunker = SentenceSemanticChunker(
            chunk_size=500, chunk_overlap=0, similarity_threshold=0.12, min_chunk_chars=120
        )
        chunks = chunker.chunk(parsed, collection="docs")
        self.assertEqual(len(chunks), 2)
        self.assertIn("Redis", chunks[0].text)
        self.assertNotIn("GDPR", chunks[0].text)
        self.assertIn("GDPR", chunks[1].text)
        self.assertNotIn("Redis", chunks[1].text)

    def test_sha256_dedup_and_atomic_version_reindexing(self) -> None:
        engine = HybridRAGEngine()
        doc_v1 = RawDocument(
            doc_id="sla_doc",
            content="# SLA\nEnterprise uptime target is 99.90% with legacy pager alerts.",
            metadata={"tenant_id": "acme"},
        )
        r1 = engine.ingest_document("docs", doc_v1)
        self.assertEqual(r1.status, "indexed")
        self.assertEqual(r1.version, 1)

        # Idempotent re-ingest of identical content -> skipped_unchanged
        r2 = engine.ingest_document("docs", doc_v1)
        self.assertEqual(r2.status, "skipped_unchanged")
        self.assertEqual(r2.version, 1)

        # Different doc_id with identical content -> skipped_duplicate
        dup = RawDocument(doc_id="sla_doc_copy", content=doc_v1.content)
        r_dup = engine.ingest_document("docs", dup)
        self.assertEqual(r_dup.status, "skipped_duplicate")
        self.assertEqual(r_dup.duplicate_of, "sla_doc")

        # Update doc_v1 -> version increments and stale chunks ("99.90%", "legacy") are purged
        doc_v2 = RawDocument(
            doc_id="sla_doc",
            content="# SLA\nEnterprise uptime target is 99.95% with automatic service credits.",
            metadata={"tenant_id": "acme"},
        )
        r3 = engine.ingest_document("docs", doc_v2)
        self.assertEqual(r3.status, "updated")
        self.assertEqual(r3.version, 2)

        _, hits_old, _ = engine.retrieve("docs", "legacy pager 99.90", expand_query=False)
        for cand in hits_old:
            self.assertNotIn("legacy pager", cand.chunk.text)

        _, hits_new, _ = engine.retrieve("docs", "99.95 service credits", expand_query=False)
        self.assertTrue(hits_new)
        self.assertIn("99.95%", hits_new[0].chunk.text)


if __name__ == "__main__":
    unittest.main()
