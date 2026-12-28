"""Configuration management for Hybrid RAG Engine."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env files."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "hybrid-rag-engine"
    app_version: str = "1.0.0"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # Ingestion & chunking defaults
    default_chunker: Literal["recursive", "semantic"] = "recursive"
    chunk_size: int = Field(default=600, ge=100, le=8000)
    chunk_overlap: int = Field(default=100, ge=0, le=2000)
    deduplicate_by_hash: bool = True

    # BM25 parameters
    bm25_k1: float = Field(default=1.5, ge=0.1, le=5.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)

    # Embeddings
    embedding_provider: Literal["hash", "openai", "bedrock"] = "hash"
    embedding_dim: int = Field(default=256, ge=32, le=3072)
    openai_api_key: Optional[str] = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Anthropic
    anthropic_api_key: Optional[str] = None
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_model: str = "claude-3-5-sonnet-20241022"

    # AWS / Bedrock
    aws_region: str = "us-east-1"
    bedrock_embedding_model: str = "amazon.titan-embed-text-v2:0"

    # Fusion & Reranking
    rrf_k: int = Field(default=60, ge=1, le=500)
    rrf_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    reranker_provider: Literal["heuristic", "cohere"] = "heuristic"
    cohere_api_key: Optional[str] = None
    cohere_rerank_url: str = "https://api.cohere.com/v1/rerank"
    cohere_rerank_model: str = "rerank-english-v3.0"

    # Generation & Verification
    synthesizer_provider: Literal["local", "openai", "anthropic"] = "local"
    default_top_k: int = Field(default=5, ge=1, le=50)
    min_confidence_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    min_claim_entailment: float = Field(default=0.35, ge=0.0, le=1.0)
    abstain_on_low_confidence: bool = True

    # Persistence & Startup
    storage_backend: Literal["memory", "sqlite", "json"] = "memory"
    storage_path: Optional[str] = None
    corpus_autoload_dir: Optional[str] = None
    default_collection: str = "enterprise_docs"
