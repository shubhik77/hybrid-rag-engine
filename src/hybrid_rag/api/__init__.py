"""FastAPI HTTP microservice layer for Hybrid RAG Engine."""

from hybrid_rag.api.app import app, create_app

__all__ = ["app", "create_app"]
