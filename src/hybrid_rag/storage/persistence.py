"""SQLite and JSON snapshot persistence for documents, chunks, and dense vectors."""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from hybrid_rag.models import Chunk, DocumentRecord


class CollectionSnapshot(BaseModel):
    """Serializable state of a single indexed collection."""

    name: str
    documents: list[DocumentRecord] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    vectors: dict[str, list[float]] = Field(default_factory=dict)


class BasePersistence(ABC):
    """Abstract storage interface for saving and reloading collection snapshots."""

    @abstractmethod
    def save_collection(self, snapshot: CollectionSnapshot) -> None:
        """Persist a full collection snapshot atomically."""

    @abstractmethod
    def load_collection(self, name: str) -> CollectionSnapshot | None:
        """Load a collection snapshot by name, or None if not found."""

    @abstractmethod
    def load_all(self) -> dict[str, CollectionSnapshot]:
        """Load all stored collections."""

    @abstractmethod
    def delete_collection(self, name: str) -> None:
        """Remove a persisted collection."""


class JSONPersistence(BasePersistence):
    """Atomic JSON file snapshot store for portable index serialization."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _read_raw(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"collections": {}}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write_raw(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp_path.replace(self.path)

    def save_collection(self, snapshot: CollectionSnapshot) -> None:
        data = self._read_raw()
        data.setdefault("collections", {})[snapshot.name] = snapshot.model_dump(mode="json")
        self._write_raw(data)

    def load_collection(self, name: str) -> CollectionSnapshot | None:
        data = self._read_raw()
        raw = data.get("collections", {}).get(name)
        return CollectionSnapshot.model_validate(raw) if raw is not None else None

    def load_all(self) -> dict[str, CollectionSnapshot]:
        data = self._read_raw()
        return {
            name: CollectionSnapshot.model_validate(raw)
            for name, raw in data.get("collections", {}).items()
        }

    def delete_collection(self, name: str) -> None:
        data = self._read_raw()
        if name in data.get("collections", {}):
            del data["collections"][name]
            self._write_raw(data)


class SQLitePersistence(BasePersistence):
    """SQLite-backed snapshot persistence with transactional collection writes."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS collections (
                    name TEXT PRIMARY KEY
                );
                CREATE TABLE IF NOT EXISTS documents (
                    collection TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (collection, doc_id)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    collection TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    PRIMARY KEY (collection, chunk_id)
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_collection_doc
                    ON chunks (collection, doc_id);
                """
            )

    def save_collection(self, snapshot: CollectionSnapshot) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO collections (name) VALUES (?)",
                (snapshot.name,),
            )
            conn.execute("DELETE FROM documents WHERE collection = ?", (snapshot.name,))
            conn.execute("DELETE FROM chunks WHERE collection = ?", (snapshot.name,))

            doc_rows = [
                (snapshot.name, doc.doc_id, doc.model_dump_json())
                for doc in snapshot.documents
            ]
            if doc_rows:
                conn.executemany(
                    "INSERT INTO documents (collection, doc_id, payload_json) VALUES (?, ?, ?)",
                    doc_rows,
                )

            chunk_rows = [
                (
                    snapshot.name,
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.model_dump_json(),
                    json.dumps(snapshot.vectors.get(chunk.chunk_id, [])),
                )
                for chunk in snapshot.chunks
            ]
            if chunk_rows:
                conn.executemany(
                    "INSERT INTO chunks (collection, chunk_id, doc_id, payload_json, vector_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    chunk_rows,
                )

    def load_collection(self, name: str) -> CollectionSnapshot | None:
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM collections WHERE name = ?", (name,)
            ).fetchone()
            if not exists:
                return None

            doc_rows = conn.execute(
                "SELECT payload_json FROM documents WHERE collection = ? ORDER BY doc_id",
                (name,),
            ).fetchall()
            chunk_rows = conn.execute(
                "SELECT chunk_id, payload_json, vector_json FROM chunks WHERE collection = ? ORDER BY chunk_id",
                (name,),
            ).fetchall()

        documents = [DocumentRecord.model_validate_json(row["payload_json"]) for row in doc_rows]
        chunks: list[Chunk] = []
        vectors: dict[str, list[float]] = {}
        for row in chunk_rows:
            chunks.append(Chunk.model_validate_json(row["payload_json"]))
            vectors[row["chunk_id"]] = json.loads(row["vector_json"])

        return CollectionSnapshot(
            name=name,
            documents=documents,
            chunks=chunks,
            vectors=vectors,
        )

    def load_all(self) -> dict[str, CollectionSnapshot]:
        with self._connect() as conn:
            rows = conn.execute("SELECT name FROM collections ORDER BY name").fetchall()
        result: dict[str, CollectionSnapshot] = {}
        for row in rows:
            snap = self.load_collection(row["name"])
            if snap is not None:
                result[row["name"]] = snap
        return result

    def delete_collection(self, name: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE collection = ?", (name,))
            conn.execute("DELETE FROM documents WHERE collection = ?", (name,))
            conn.execute("DELETE FROM collections WHERE name = ?", (name,))
