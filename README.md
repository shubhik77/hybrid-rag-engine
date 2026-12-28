# Hybrid RAG Engine

Production-grade **Hybrid Retrieval-Augmented Generation (RAG) Microservice** built in Python 3.12 + FastAPI. Designed for enterprise knowledge retrieval where **exact identifier recall**, **semantic coverage**, **strict inline citation grounding**, **idempotent document versioning**, and **low-confidence refusal guardrails** are non-negotiable.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion & Chunking Pipeline"]
        SRC["Local FS / AWS S3 / REST API"] --> PARSE["Multi-Format Parser<br/>(Markdown, HTML, JSON, Text)"]
        PARSE --> HASH["SHA-256 Content Hash<br/>Dedup & Atomic Versioning"]
        HASH --> CHUNK["Chunkers<br/>(Recursive Heading-Aware /<br/>Sentence Semantic)"]
    end

    subgraph Storage["Multi-Collection Hybrid Index"]
        CHUNK --> BM25["Okapi BM25 Index<br/>(k1, b, Technical Tokenizer)"]
        CHUNK --> EMB["Pluggable Embedder<br/>(HashProjection / OpenAI / Bedrock)"]
        EMB --> VEC["Dense Vector Store<br/>(Cosine + Metadata Pre-Filter)"]
        BM25 <--> SNAP["SQLite / JSON Snapshot<br/>Persistence"]
        VEC <--> SNAP
    end

    subgraph Query["Online RAG & Verification Pipeline"]
        Q["User Query + Metadata Filter"] --> REWRITE["Query Analyzer & Expander<br/>(Sub-queries + Domain Synonyms)"]
        REWRITE --> BM25
        REWRITE --> VEC
        BM25 --> RRF["Reciprocal Rank Fusion (RRF)<br/>(alpha, k + Rank Provenance)"]
        VEC --> RRF
        RRF --> RERANK["Cross-Encoder Reranker<br/>(Heuristic Proximity / Cohere)"]
        RERANK --> GATE{"Confidence >=<br/>Threshold?"}
        GATE -- No --> ABSTAIN["Abstention Guardrail<br/>(Safe Refusal Response)"]
        GATE -- Yes --> SYNTH["Grounded Synthesizer<br/>(Local Extractive / OpenAI / Anthropic)"]
        SYNTH --> VERIFY["Post-Generation Citation Verifier<br/>(Claim Split + Entailment + Numeric Audit)"]
        VERIFY --> RESP["JSON / SSE Stream Response<br/>(Answer, Citations, Grounding Score, Latency)"]
    end
```

---

## Why Hybrid Retrieval (BM25 + Vector + RRF + Rerank) Beats Vector-Only RAG

Naive vector-only RAG fails systematically on enterprise technical corpora. This engine combines four complementary retrieval stages:

1. **Exact Identifier Recall via Okapi BM25**: Dense embeddings compress rare technical tokens such as `HTTP 429`, `AES-256-GCM`, `SEV-1`, `GDPR Article 17`, `X-RateLimit-Reset`, or `minAvailable: 2` into approximate neighborhoods. Our pure-Python Okapi BM25 index preserves compound tokens alongside sub-tokens (`aes-256-gcm` + `aes`, `256`, `gcm`) so exact identifier lookups rank `#1`.
2. **Conceptual & Morphological Recall via Dense Vectors**: When a user asks *"how do we throttle abusive callers?"* against a document titled *"API Rate Limiting Architecture"*, lexical search alone can miss vocabulary gaps. Dense L2-normalized vectors (using deterministic `HashProjectionEmbedder` with unigrams, bigrams, and character n-grams offline/CI, or `OpenAIEmbedder` / `BedrockEmbedder` in production) retrieve semantically aligned chunks.
3. **Scale-Invariant Merging via Reciprocal Rank Fusion (RRF)**: Raw BM25 scores (`0..25+`) and cosine similarities (`-1..1`) are not on comparable scales. RRF combines rank positions cleanly via:
   $$\text{RRF}(d) = (1 - \alpha)\frac{1}{k + r_{\text{BM25}}(d)} + \alpha\frac{1}{k + r_{\text{vec}}(d)}$$
   returning full per-chunk provenance (`bm25_rank`, `bm25_score`, `vector_rank`, `vector_score`, `rrf_score`).
4. **Precision Sharpening via Second-Stage Reranking**: RRF optimizes recall in the top 20 candidates. The reranker (`HeuristicCrossEncoderReranker` or Cohere `/v1/rerank` adapter) inspects fine-grained query-chunk interaction—term coverage, phrase bigrams, minimum token-window proximity, and heading breadcrumb match—producing calibrated `[0.0, 1.0]` confidence scores that also drive the abstention guardrail.

---

## Post-Generation Citation Verification & Hallucination Guardrails

Every generated answer passes through `CitationVerifier`:

- **Atomic Claim Decomposition**: Splits prose and lists into verifiable claims while preserving `[doc_id:chunk_idx]` inline citations.
- **Citation Integrity Audit**: Flags uncited claims (`uncited`) and hallucinated chunk references (`invalid_citation`).
- **Entailment & Numeric Consistency Check**: Computes lexical token recall + dense semantic similarity against cited chunk text, and penalizes fabricated numbers/percentages/SLAs (e.g., citing `99.99%` when the source states `99.95%`).
- **Low-Confidence Abstention Guardrail**: If top reranked confidence falls below `HYBRID_RAG_MIN_CONFIDENCE_THRESHOLD`, the engine refuses safely (`abstained: true`) instead of hallucinating on out-of-domain queries.

---

## Quickstart

### 1. Run the Offline Demo (Zero API Keys Required)

```bash
PYTHONPATH=src python3 scripts/demo_rag.py
```

This ingests the 5 enterprise markdown documents in `data/sample_corpus/`, runs multi-part technical queries, displays BM25/Vector/RRF/Rerank provenance tables, and demonstrates the abstention guardrail on an out-of-domain question.

### 2. Start the FastAPI Microservice

```bash
PYTHONPATH=src HYBRID_RAG_CORPUS_AUTOLOAD_DIR=data/sample_corpus \
  uvicorn hybrid_rag.api.app:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 3. Run the Test Suite

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## REST & SSE API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness/readiness probe with provider and collection status |
| `GET` | `/v1/collections` | List indexed collections with document & chunk counts |
| `POST` | `/v1/collections/{collection}/documents` | Ingest or atomically update a single document (Markdown/HTML/JSON/Text) |
| `POST` | `/v1/collections/{collection}/documents/batch` | Batch ingest with SHA-256 deduplication and versioning report |
| `POST` | `/v1/collections/{collection}/ingest/s3` | Trigger AWS S3 bucket/prefix ingestion via `boto3` |
| `DELETE` | `/v1/collections/{collection}/documents/{doc_id}` | Atomically delete document and purge stale BM25 + Vector chunks |
| `POST` | `/v1/collections/{collection}/retrieve` | Pure hybrid retrieval returning BM25, vector, RRF, and rerank scores |
| `POST` | `/v1/collections/{collection}/query` | Full RAG pipeline with grounding verification; set `"stream": true` for SSE |

### Example: Ingest Document

```bash
curl -X POST http://localhost:8000/v1/collections/enterprise_docs/documents \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "runbook_custom",
    "content_type": "markdown",
    "content": "# Database Failover\n## Primary Promotion\nPromote standby within 3 minutes using patronictl switchover.",
    "metadata": {"tenant_id": "acme", "source_type": "runbook", "tags": ["postgres", "sre"]}
  }'
```

### Example: Full Grounded RAG Query with Metadata Pre-Filter

```bash
curl -X POST http://localhost:8000/v1/collections/enterprise_docs/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the Enterprise tier burst capacity and HTTP 429 retry policy?",
    "top_k": 4,
    "filter": {"tenant_id": "acme"},
    "stream": false
  }'
```

### Example: Server-Sent Events (SSE) Streaming Query

```bash
curl -N -X POST http://localhost:8000/v1/collections/enterprise_docs/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How does Argo Rollouts canary promotion work?", "stream": true}'
```

Streamed events follow the lifecycle: `retrieval` -> `token` (incremental deltas) -> `verification` (citations, `grounding_score`, per-stage latency) -> `done`.

---

## Project Layout

```text
hybrid-rag-engine/
├── data/sample_corpus/          # 5 realistic enterprise technical markdown documents
├── deploy/terraform/main.tf     # AWS S3 (KMS-encrypted) + ECS Fargate deployment skeleton
├── scripts/demo_rag.py          # Rich CLI demo with provenance tables & guardrail showcase
├── src/hybrid_rag/
│   ├── api/                     # FastAPI app, REST routes, SSE streaming, Pydantic schemas
│   ├── generation/              # Query rewriter, pluggable synthesizers, citation verifier
│   ├── ingestion/               # Multi-format parsers, recursive & semantic chunkers, FS/S3 loaders
│   ├── retrieval/               # Technical tokenizer, Okapi BM25, dense vector store, RRF, rerankers
│   ├── storage/                 # Atomic SQLite & JSON index snapshot persistence
│   ├── config.py                # Pydantic Settings (.env / HYBRID_RAG_* env vars)
│   ├── engine.py                # Thread-safe multi-collection HybridRAGEngine orchestrator
│   └── models.py                # Strict Pydantic v2 domain models
├── tests/                       # 25+ unit & integration tests covering all subsystems & FastAPI E2E
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## Deployment

- **Docker Compose**: `docker compose up --build` (mounts persistent SQLite snapshot volume and autoloads `data/sample_corpus`).
- **AWS ECS Fargate + S3 + Bedrock**: See `deploy/terraform/main.tf` for the KMS-encrypted S3 corpus bucket, least-privilege IAM roles for S3 + Bedrock Titan embeddings, CloudWatch logs, and ECS Fargate service definition.
