"""
Phase 6: ChromaDB vector store service.

Provides ``VectorStoreService`` which wraps a ChromaDB ``PersistentClient``
for upserting document chunks and performing similarity search.

The vector database is stored at the project root under
``data/vector_db/chroma`` (not inside ``backend/``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

from app.services.chunking_service import TextChunk
from app.services.embedding_service import EmbeddingService

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

# PROJECT_ROOT = parent of the ``backend/`` directory
_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent  # .../backend
PROJECT_ROOT = _BACKEND_DIR.parent  # .../ai-personal-notes-rag

VECTOR_DB_PATH = PROJECT_ROOT / "data" / "vector_db" / "chroma"


class VectorStoreService:
    """High-level wrapper around a ChromaDB persistent collection.

    Usage::

        svc = VectorStoreService()
        n = svc.add_chunks(chunks)
        results = svc.similarity_search("my query", top_k=3)
        print(svc.count())
        svc.reset_collection()
    """

    def __init__(self, collection_name: str = "personal_notes") -> None:
        import chromadb

        self._collection_name = collection_name
        self._embedding_service = EmbeddingService()

        # Ensure the persist directory exists
        VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: List[TextChunk]) -> int:
        """Upsert chunks into the ChromaDB collection.

        Args:
            chunks: Non-empty list of ``TextChunk`` objects.

        Returns:
            Number of chunks upserted.

        Raises:
            ValueError: If *chunks* is ``None`` or empty.
        """
        if not chunks:
            raise ValueError("chunks must be a non-empty list")

        # Prepare texts for batch embedding
        texts = [c.text for c in chunks]
        embeddings = self._embedding_service.embed_texts(texts)

        # Build parallel lists for ChromaDB upsert
        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[dict[str, Any]] = []

        for chunk in chunks:
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)

            # Merge chunk.metadata with chunk_id and document_id
            meta = dict(chunk.metadata)
            meta["chunk_id"] = chunk.chunk_id
            meta["document_id"] = chunk.document_id
            metadatas.append(meta)

        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return len(chunks)

    def similarity_search(
        self, query: str, top_k: int = 5
    ) -> List[dict[str, Any]]:
        """Search for chunks similar to *query*.

        Args:
            query: Non-empty query string.
            top_k: Maximum number of results to return (default 5).

        Returns:
            A list of dicts, each containing:
            - ``chunk_id``
            - ``text``
            - ``metadata``
            - ``distance``

        Raises:
            ValueError: If *query* is empty or whitespace-only.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        query_embedding = self._embedding_service.embed_text(query)

        # Clamp top_k to collection size to avoid ChromaDB errors
        n_items = self._collection.count()
        if n_items == 0:
            return []

        effective_k = min(top_k, n_items)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=effective_k,
            include=["documents", "metadatas", "distances"],
        )

        # Unpack ChromaDB results (lists-of-lists for batch queries)
        ids_list = results.get("ids", [[]])[0]
        docs_list = results.get("documents", [[]])[0]
        metas_list = results.get("metadatas", [[]])[0]
        dists_list = results.get("distances", [[]])[0]

        output: List[dict[str, Any]] = []
        for chunk_id, text, metadata, distance in zip(
            ids_list, docs_list, metas_list, dists_list
        ):
            output.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": metadata,
                    "distance": distance,
                }
            )

        return output

    def count(self) -> int:
        """Return the number of items in the collection."""
        return self._collection.count()

    def reset_collection(self) -> None:
        """Delete and recreate the collection, removing all data."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )