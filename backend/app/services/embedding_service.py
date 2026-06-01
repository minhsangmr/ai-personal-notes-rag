"""
Phase 5: Local embedding service using fastembed.
Provides document embedding via the BAAI/bge-small-en-v1.5 model.
Lazy-loads the model on first use — no import‑time loading.
"""

from __future__ import annotations

from typing import List


class EmbeddingService:
    """Thread‑safe embedding service backed by fastembed.TextEmbedding.

    The underlying ONNX model is loaded lazily when the first embedding
    request arrives, so importing this module is cheap.

    Usage::

        svc = EmbeddingService()
        vec = svc.embed_text("some text")
        vecs = svc.embed_texts(["text a", "text b"])
        dim = svc.get_embedding_dimension()
    """

    DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or self.DEFAULT_MODEL
        self._model: "TextEmbedding | None" = None  # lazy
        self._dimension: int | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_text(self, text: str) -> List[float]:
        """Embed a single text string.

        Args:
            text: Input text (plain string).

        Returns:
            A list of floats representing the embedding vector.

        Raises:
            ValueError: If *text* is ``None``, empty, or only whitespace.
            RuntimeError: If the underlying model fails to load.
        """
        stripped = self._validate_single(text)
        model = self._get_model()
        # embed() accepts a single str directly
        (vec,) = list(model.embed(stripped, batch_size=1))
        return vec.tolist()

    def embed_texts(
        self, texts: List[str], batch_size: int = 32
    ) -> List[List[float]]:
        """Embed a list of texts.

        Args:
            texts: Non‑empty list of text strings.
            batch_size: How many texts to process per ONNX inference
                batch (default 32).

        Returns:
            A list of embedding vectors, one per input text.

        Raises:
            ValueError: If *texts* is ``None``, empty, or any text is
                empty/whitespace.
            RuntimeError: If the underlying model fails to load.
        """
        self._validate_list(texts)
        model = self._get_model()
        # Strip whitespace from every text before embedding
        cleaned = [t.strip() for t in texts]
        vecs = list(model.embed(cleaned, batch_size=batch_size))
        return [v.tolist() for v in vecs]

    def get_embedding_dimension(self) -> int:
        """Return the dimensionality of the embedding vectors.

        The first call triggers a model load if necessary.
        """
        if self._dimension is None:
            # Trigger a dummy embedding to discover dimension.
            _ = self._get_model()
            self._dimension = self._model.embedding_size  # type: ignore[union-attr]
        return self._dimension

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_model(self) -> "TextEmbedding":
        """Lazy‑load and return the underlying TextEmbedding model."""
        if self._model is not None:
            return self._model

        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self._model_name,
                lazy_load=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load embedding model '{self._model_name}': {exc}"
            ) from exc

        # Record dimension after loading so subsequent calls are fast.
        if self._model is not None:
            self._dimension = self._model.embedding_size
        return self._model

    @staticmethod
    def _validate_single(text: str) -> str:
        if text is None or not text.strip():
            raise ValueError("Input text must be a non‑empty string")
        return text.strip()

    @staticmethod
    def _validate_list(texts: List[str]) -> None:
        if texts is None or len(texts) == 0:
            raise ValueError("Texts list must be non‑empty")
        for i, t in enumerate(texts):
            if t is None or not t.strip():
                raise ValueError(
                    f"Text at index {i} is empty or only whitespace"
                )