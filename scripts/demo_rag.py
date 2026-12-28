"""Interactive CLI demo showcasing Hybrid RAG ingestion, retrieval, citations, and guardrails."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from hybrid_rag.config import Settings
from hybrid_rag.engine import HybridRAGEngine


def main() -> None:
    console = Console()
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "sample_corpus"

    engine = HybridRAGEngine(settings=Settings())
    report = engine.ingest_directory("enterprise_docs", corpus_dir, tenant_id="acme")

    console.print(
        Panel.fit(
            f"[bold cyan]Hybrid RAG Engine Demo[/bold cyan]\n"
            f"Collection: [green]{report.collection}[/green] | "
            f"Indexed: [bold]{report.indexed}[/bold] docs | "
            f"Total Chunks: [bold]{engine.list_collections()[0].chunk_count}[/bold]",
            border_style="cyan",
        )
    )

    sample_queries = [
        "What are the SEV-1 MTTA and MTTR targets and how do we rollback a broken Kubernetes rollout?",
        "What HTTP 429 headers does our rate limiter return and what is the Enterprise tier burst capacity?",
        "How long do we have to complete a GDPR Article 17 erasure request and what encryption is required at rest?",
        "What service credit do Enterprise customers receive if monthly uptime drops to 98.5%?",
        "What is the cafeteria lunch menu for next Tuesday?",  # Triggers refusal guardrail
    ]

    for idx, question in enumerate(sample_queries, start=1):
        res = engine.query("enterprise_docs", question, top_k=4)

        console.print(f"\n[bold yellow]Q{idx}:[/bold yellow] {question}")
        console.print(
            f"[dim]Intent: {res.query_plan.intent} | Sub-queries: {len(res.query_plan.sub_queries)} "
            f"| Expanded terms: {', '.join(res.query_plan.expanded_terms[:6]) or 'none'}[/dim]"
        )

        border = "red" if res.abstained else "green"
        title = (
            "ABSTAINED (Low-Confidence Guardrail)"
            if res.abstained
            else f"Grounded Answer (Grounding Score: {res.verification.grounding_score:.2f})"
        )
        console.print(Panel(escape(res.answer), title=title, border_style=border))

        if res.retrieved_chunks:
            table = Table(title="Top Hybrid Retrieval Provenance", show_lines=False)
            table.add_column("Chunk ID", style="cyan")
            table.add_column("Heading", style="white")
            table.add_column("BM25", justify="right")
            table.add_column("Vector", justify="right")
            table.add_column("RRF", justify="right")
            table.add_column("Rerank", justify="right", style="bold green")

            for cand in res.retrieved_chunks[:3]:
                bm25_str = f"#{cand.bm25_rank} ({cand.bm25_score:.2f})" if cand.bm25_rank else "-"
                vec_str = f"#{cand.vector_rank} ({cand.vector_score:.3f})" if cand.vector_rank else "-"
                table.add_row(
                    cand.chunk.chunk_id,
                    " > ".join(cand.chunk.heading_path[-2:]) or cand.chunk.title,
                    bm25_str,
                    vec_str,
                    f"{cand.rrf_score:.4f}",
                    f"{cand.rerank_score:.3f}",
                )
            console.print(table)

        console.print(
            f"[dim]Latency: total={res.latency.total_ms:.2f}ms "
            f"(rewrite={res.latency.query_rewrite_ms:.2f}ms, bm25={res.latency.bm25_ms:.2f}ms, "
            f"vec={res.latency.vector_ms:.2f}ms, rerank={res.latency.rerank_ms:.2f}ms, "
            f"verify={res.latency.verification_ms:.2f}ms)[/dim]"
        )


if __name__ == "__main__":
    main()
