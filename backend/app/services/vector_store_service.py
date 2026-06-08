"""
Phase 6: Qdrant vector store service.

Provides ``VectorStoreService`` which wraps a Qdrant ``QdrantClient``
for upserting document chunks and performing similarity search.

The vector database is stored at the project root under
``data/vector_db/qdrant`` (not inside ``backend/``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

from app.core.config import settings
from app.services.chunking_service import TextChunk
from app.services.embedding_service import EmbeddingService

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

# Resolve path from central settings
VECTOR_DB_PATH = Path(settings.STORAGE_DIR) / "qdrant"


class VectorStoreService:
    """High-level wrapper around a Qdrant persistent collection.

    Usage::

        svc = VectorStoreService()
        n = svc.add_chunks(chunks)
        results = svc.similarity_search("my query", top_k=3)
        print(svc.count())
        svc.reset_collection()
    """

    def __init__(self, collection_name: str | None = None) -> None:
        import qdrant_client
        from qdrant_client.models import VectorParams, Distance

        self._collection_name = collection_name or settings.QDRANT_COLLECTION
        self._embedding_service = EmbeddingService(model_name=settings.EMBEDDING_MODEL)

        # Ensure the persist directory exists
        VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

        self._client = qdrant_client.QdrantClient(path=str(VECTOR_DB_PATH))
        
        if not self._client.collection_exists(self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=self._embedding_service.get_embedding_dimension(),
                    distance=Distance.COSINE
                )
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: List[TextChunk]) -> int:
        """Upsert chunks into the Qdrant collection.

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

        from qdrant_client.models import PointStruct
        import uuid

        points = []
        for chunk, emb in zip(chunks, embeddings):
            # Merge chunk.metadata with chunk_id, document_id, and text
            meta = dict(chunk.metadata)
            meta["chunk_id"] = chunk.chunk_id
            meta["document_id"] = chunk.document_id
            meta["text"] = chunk.text

            # Qdrant IDs must be UUIDs or integers. 
            # We hash chunk_id to a deterministic UUID.
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))

            points.append(
                PointStruct(
                    id=point_id,
                    vector=emb,
                    payload=meta
                )
            )

        self._client.upsert(
            collection_name=self._collection_name,
            points=points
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

        # Qdrant will handle if top_k is larger than collection size gracefully
        results = self._client.search(
            collection_name=self._collection_name,
            query_vector=query_embedding,
            limit=top_k,
            with_payload=True
        )

        output: List[dict[str, Any]] = []
        for hit in results:
            payload = dict(hit.payload or {})
            text = payload.pop("text", "")
            chunk_id = payload.get("chunk_id", "")

            output.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "metadata": payload,
                    "distance": hit.score,
                }
            )

        return output

    def count(self) -> int:
        """Return the number of items in the collection."""
        res = self._client.count(collection_name=self._collection_name)
        return res.count

    def reset_collection(self) -> None:
        """Delete and recreate the collection, removing all data."""
        from qdrant_client.models import VectorParams, Distance

        if self._client.collection_exists(self._collection_name):
            self._client.delete_collection(self._collection_name)
            
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=VectorParams(
                size=self._embedding_service.get_embedding_dimension(),
                distance=Distance.COSINE
            )
        )
