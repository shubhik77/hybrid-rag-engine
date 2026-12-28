"""Unit tests for query rewriting, grounded synthesis, citation verification, and abstention."""

from __future__ import annotations

from pathlib import Path
import unittest

from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine
from hybrid_rag.generation.query_rewriter import QueryAnalyzerExpander
from hybrid_rag.generation.verifier import CitationVerifier
from hybrid_rag.models import Chunk, RetrievalCandidate


class TestGenerationAndVerification(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus_dir = Path(__file__).resolve().parents[1] / "data" / "sample_corpus"
        self.engine = HybridRAGEngine(settings=Settings())
        self.engine.ingest_directory("enterprise", self.corpus_dir, tenant_id="acme")

    def test_query_expander_decomposes_compound_queries_and_expands_acronyms(self) -> None:
        rewriter = QueryAnalyzerExpander()
        plan = rewriter.analyze("What is our SEV-1 MTTA target and how do we handle PII GDPR erasure?")
        self.assertGreaterEqual(len(plan.sub_queries), 3)
        self.assertIn("personally identifiable information", plan.expanded_terms)
        self.assertIn("mean time to acknowledge", plan.expanded_terms)

    def test_grounded_synthesis_and_verifier_pass_on_valid_corpus_query(self) -> None:
        res = self.engine.query(
            "enterprise",
            "What is the Enterprise Monthly Uptime Percentage SLA and Net-30 invoicing policy?",
            top_k=4,
        )
        self.assertFalse(res.abstained)
        self.assertIn("99.95%", res.answer)
        self.assertGreater(len(res.citations), 0)
        self.assertGreaterEqual(res.verification.grounding_score, 0.75)
        self.assertEqual(res.verification.invalid_citations, [])
        self.assertGreater(res.latency.total_ms, 0.0)

    def test_verifier_detects_supported_vs_hallucinated_and_invalid_claims(self) -> None:
        verifier = CitationVerifier(min_claim_entailment=0.35)
        chunk = Chunk(
            chunk_id="sla:0",
            doc_id="sla",
            chunk_idx=0,
            collection="enterprise",
            title="Billing SLA",
            heading_path=["Billing SLA"],
            text=(
                "We guarantee a 99.95% Monthly Uptime Percentage for Enterprise APIs. "
                "Invoices are issued on the 1st of each month with Net-30 payment terms."
            ),
        )
        candidates = [RetrievalCandidate(chunk=chunk, rrf_score=0.016, rerank_score=0.88)]

        mixed_answer = (
            "Enterprise APIs carry a 99.95% Monthly Uptime Percentage guarantee. [sla:0] "
            "Enterprise APIs guarantee 99.999% uptime and free GPU clusters. [sla:0] "
            "Customers can pay in Dogecoin according to policy. [nonexistent_doc:9] "
            "This sentence has no citation at all."
        )
        report = verifier.verify(mixed_answer, candidates)

        self.assertEqual(report.total_claims, 4)
        self.assertEqual(report.supported_claims, 1)
        self.assertEqual(report.unsupported_claims, 3)
        self.assertAlmostEqual(report.grounding_score, 0.25, places=4)
        self.assertIn("nonexistent_doc:9", report.invalid_citations)

        statuses = [c.status for c in report.claims]
        self.assertEqual(statuses, ["supported", "unsupported", "invalid_citation", "uncited"])

    def test_low_confidence_abstention_guardrail_refuses_ood_query(self) -> None:
        res = self.engine.query(
            "enterprise",
            "What are the migration patterns of emperor penguins in Antarctica?",
            top_k=4,
        )
        self.assertTrue(res.abstained)
        self.assertTrue(res.verification.abstained)
        self.assertIsNotNone(res.verification.abstention_reason)
        self.assertEqual(res.citations, [])
        self.assertIn("cannot answer", res.answer.lower())

    def test_openai_and_anthropic_synthesizer_adapters_with_mock_http(self) -> None:
        import httpx
        from hybrid_rag.generation.synthesizer import AnthropicSynthesizer, OpenAISynthesizer

        chunk = Chunk(
            chunk_id="ops:0",
            doc_id="ops",
            chunk_idx=0,
            collection="enterprise",
            title="Ops",
            heading_path=["Ops"],
            text="MTTA target for SEV-1 is 5 minutes.",
        )
        cands = [RetrievalCandidate(chunk=chunk, rrf_score=0.016, rerank_score=0.9)]

        oa_client = httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": "SEV-1 MTTA is 5 minutes. [ops:0]"}}]},
                )
            )
        )
        oa_synth = OpenAISynthesizer(api_key="sk-test", http_client=oa_client)
        self.assertIn("[ops:0]", oa_synth.synthesize("What is SEV-1 MTTA?", cands))

        anth_client = httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"content": [{"type": "text", "text": "The SEV-1 MTTA target is 5 minutes. [ops:0]"}]},
                )
            )
        )
        anth_synth = AnthropicSynthesizer(api_key="sk-ant-test", http_client=anth_client)
        self.assertIn("[ops:0]", anth_synth.synthesize("What is SEV-1 MTTA?", cands))


if __name__ == "__main__":
    unittest.main()
