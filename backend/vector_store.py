"""Persistent ChromaDB vector store and document registry management."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from backend.config import get_settings
from backend.embeddings import get_embeddings


class VectorStoreManager:
    """Manages persistent ChromaDB storage and document metadata."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        collection_name: str | None = None,
        upload_dir: Path | None = None,
        embedding_model: str | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = persist_dir or settings.chroma_path
        self.collection_name = collection_name or settings.collection_name
        self.upload_dir = upload_dir or settings.upload_path
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        self.registry_path = self.persist_dir / "documents_registry.json"
        self.embeddings = get_embeddings(embedding_model)

        # Persistent Chroma client ensures data survives application restarts
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.vector_store = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )

    def _load_registry(self) -> dict[str, dict[str, Any]]:
        if not self.registry_path.exists():
            return {}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_registry(self, registry: dict[str, dict[str, Any]]) -> None:
        self.registry_path.write_text(
            json.dumps(registry, indent=2), encoding="utf-8"
        )

    def is_duplicate(self, filename: str, file_hash: str) -> tuple[bool, str]:
        """Check whether a document with the same hash or filename is already indexed."""
        registry = self._load_registry()
        if filename in registry:
            return True, f"'{filename}' is already uploaded."
        for existing_name, meta in registry.items():
            if meta.get("file_hash") == file_hash:
                return (
                    True,
                    f"Duplicate content detected: matches already indexed '{existing_name}'.",
                )
        return False, ""

    def add_documents(
        self,
        chunks: list[Document],
        filename: str,
        file_hash: str,
        total_pages: int,
    ) -> dict[str, Any]:
        """Add document chunks to ChromaDB and record metadata in the registry."""
        ids = [f"{file_hash[:12]}_{i}" for i in range(len(chunks))]
        self.vector_store.add_documents(documents=chunks, ids=ids)

        record = {
            "filename": filename,
            "file_hash": file_hash,
            "total_pages": total_pages,
            "chunk_count": len(chunks),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        registry = self._load_registry()
        registry[filename] = record
        self._save_registry(registry)
        return record

    def list_documents(self) -> list[dict[str, Any]]:
        """Return all indexed documents sorted by upload time (newest first)."""
        registry = self._load_registry()
        docs = list(registry.values())
        docs.sort(key=lambda d: d.get("uploaded_at", ""), reverse=True)
        return docs

    def has_documents(self) -> bool:
        """Return True if at least one document is indexed."""
        return len(self._load_registry()) > 0

    def delete_document(self, filename: str) -> bool:
        """Delete a document's vectors from ChromaDB, its file on disk, and registry entry."""
        registry = self._load_registry()
        if filename not in registry:
            return False

        # Delete vectors matching this source filename
        collection = self.client.get_or_create_collection(self.collection_name)
        collection.delete(where={"source": filename})

        # Remove from registry
        del registry[filename]
        self._save_registry(registry)

        # Remove uploaded PDF file if present
        pdf_path = self.upload_dir / filename
        if pdf_path.exists():
            pdf_path.unlink()

        return True

    def similarity_search_with_scores(
        self, query: str, k: int = 4
    ) -> list[tuple[Document, float]]:
        """Search ChromaDB and return (Document, similarity_score in [0, 1]) pairs."""
        if not self.has_documents():
            return []

        results = self.vector_store.similarity_search_with_relevance_scores(
            query, k=k
        )
        # Clamp scores into [0.0, 1.0] for clean display
        normalized: list[tuple[Document, float]] = []
        for doc, score in results:
            clamped = max(0.0, min(1.0, float(score)))
            normalized.append((doc, clamped))
        return normalized
