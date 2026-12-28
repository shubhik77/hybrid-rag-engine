"""Dense vector index and pluggable embedding providers (Hash, OpenAI, AWS Bedrock)."""

from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, Optional

import boto3
import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from hybrid_rag.config import Settings
from hybrid_rag.models import Chunk, MetadataFilter
from hybrid_rag.retrieval.tokenizer import extract_char_ngrams, tokenize


def l2_normalize(vector: list[float]) -> list[float]:
    """Return an L2-normalized copy of ``vector``."""
    norm = math.sqrt(math.fsum(x * x for x in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [x / norm for x in vector]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length dense vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = math.fsum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(math.fsum(a * a for a in vec_a))
    norm_b = math.sqrt(math.fsum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


class BaseEmbedder(ABC):
    """Pluggable interface for dense text embeddings."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of output vectors."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into dense vectors."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        vectors = self.embed_texts([text])
        return vectors[0] if vectors else [0.0] * self.dimension


class HashProjectionEmbedder(BaseEmbedder):
    """Deterministic offline dense embedder via signed feature hashing + n-grams.

    Projects word unigrams, bigrams, and character 3-4 grams into an L2-normalized
    dense vector space using blake2b feature hashing with dual signed projections.
    Requires zero network access or third-party ML libraries, making CI and local
    benchmarking fast and reproducible.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim < 16:
            raise ValueError("Embedding dimension must be >= 16")
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _hash_project(self, feature: str, weight: float, vec: list[float]) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=12).digest()
        idx1 = int.from_bytes(digest[0:4], "big") % self._dim
        sign1 = 1.0 if (digest[4] & 1) == 0 else -1.0
        idx2 = int.from_bytes(digest[5:9], "big") % self._dim
        sign2 = 1.0 if (digest[9] & 1) == 0 else -1.0
        vec[idx1] += sign1 * weight
        vec[idx2] += sign2 * (weight * 0.5)

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = tokenize(text, remove_stopwords=True, include_subtokens=True)
        if not tokens:
            return vec

        # Unigrams with sublinear TF
        for token, count in Counter(tokens).items():
            weight = 2.0 * (1.0 + math.log(count))
            self._hash_project(f"w:{token}", weight, vec)
            for ngram in extract_char_ngrams(token, min_n=3, max_n=4):
                self._hash_project(f"c:{ngram}", 0.45, vec)

        # Bigrams preserve phrase semantics (e.g., "token bucket", "service credit")
        for i in range(len(tokens) - 1):
            bigram = f"b:{tokens[i]}_{tokens[i + 1]}"
            self._hash_project(bigram, 1.5, vec)

        return l2_normalize(vec)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]


class OpenAIEmbedder(BaseEmbedder):
    """Live OpenAI-compatible embeddings provider over HTTPX with retries."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dim: int = 1536,
        timeout: float = 30.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dim = dim
        self._timeout = timeout
        self._http_client = http_client

    @property
    def dimension(self) -> int:
        return self._dim

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        reraise=True,
    )
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self._model, "input": texts}
        if self._http_client is not None:
            resp = self._http_client.post(f"{self._base_url}/embeddings", headers=headers, json=payload)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(f"{self._base_url}/embeddings", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        data.sort(key=lambda item: item.get("index", 0))
        vectors = [l2_normalize([float(v) for v in item["embedding"]]) for item in data]
        if vectors:
            self._dim = len(vectors[0])
        return vectors


class BedrockEmbedder(BaseEmbedder):
    """AWS Bedrock Titan embeddings adapter via boto3 with injectable client."""

    def __init__(
        self,
        model_id: str = "amazon.titan-embed-text-v2:0",
        region_name: str = "us-east-1",
        dim: int = 1024,
        bedrock_client: Any | None = None,
    ) -> None:
        self._model_id = model_id
        self._region_name = region_name
        self._dim = dim
        self._client = bedrock_client

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = boto3.client("bedrock-runtime", region_name=self._region_name)
        return self._client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            body = json.dumps({"inputText": text, "dimensions": self._dim, "normalize": True})
            response = self.client.invoke_model(
                modelId=self._model_id,
                body=body,
                accept="application/json",
                contentType="application/json",
            )
            raw_body = response["body"].read()
            parsed = json.loads(raw_body.decode("utf-8") if isinstance(raw_body, (bytes, bytearray)) else raw_body)
            embedding = [float(v) for v in parsed["embedding"]]
            vectors.append(l2_normalize(embedding))
        return vectors


def build_embedder(settings: Settings) -> BaseEmbedder:
    """Instantiate the configured embedding backend."""
    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("HYBRID_RAG_OPENAI_API_KEY is required for openai embeddings")
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
            base_url=settings.openai_base_url,
            dim=settings.embedding_dim,
        )
    if settings.embedding_provider == "bedrock":
        return BedrockEmbedder(
            model_id=settings.bedrock_embedding_model,
            region_name=settings.aws_region,
            dim=settings.embedding_dim,
        )
    return HashProjectionEmbedder(dim=settings.embedding_dim)


class DenseVectorStore:
    """In-memory dense vector store with cosine similarity and metadata pre-filtering."""

    def __init__(self, embedder: BaseEmbedder) -> None:
        self.embedder = embedder
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def dimension(self) -> int:
        return self.embedder.dimension

    def add_chunks(
        self,
        chunks: list[Chunk],
        vectors: Optional[list[list[float]]] = None,
    ) -> list[list[float]]:
        """Embed (if vectors not provided) and store chunks."""
        if not chunks:
            return []
        computed = vectors if vectors is not None else self.embedder.embed_texts([c.text for c in chunks])
        if len(computed) != len(chunks):
            raise ValueError("Number of vectors must match number of chunks")
        for chunk, vec in zip(chunks, computed):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = l2_normalize(vec)
        return computed

    def get_vector(self, chunk_id: str) -> Optional[list[float]]:
        return self._vectors.get(chunk_id)

    def remove_document(self, doc_id: str) -> int:
        """Atomically remove all chunk vectors belonging to ``doc_id``."""
        to_remove = [cid for cid, ch in self._chunks.items() if ch.doc_id == doc_id]
        for cid in to_remove:
            self._chunks.pop(cid, None)
            self._vectors.pop(cid, None)
        return len(to_remove)

    def search(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: Optional[MetadataFilter] = None,
    ) -> list[tuple[Chunk, float]]:
        """Run pre-filtered dense cosine similarity search."""
        if not self._chunks or top_k <= 0:
            return []

        q_vec = self.embedder.embed_query(query)
        scored: list[tuple[str, float]] = []
        for chunk_id, chunk in self._chunks.items():
            if metadata_filter is not None and not metadata_filter.matches(chunk.metadata, chunk.doc_id):
                continue
            vec = self._vectors[chunk_id]
            sim = math.fsum(a * b for a, b in zip(q_vec, vec))
            scored.append((chunk_id, sim))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return [(self._chunks[cid], round(score, 6)) for cid, score in scored[:top_k]]

    def clear(self) -> None:
        self._chunks.clear()
        self._vectors.clear()
