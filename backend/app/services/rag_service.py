"""
Phase 3: RAG Service.
Handles retrieval logic and citation formatting.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import jinja2
from app.core.config import settings
from app.schemas.rag import ChunkMetadata, Citation, RetrievedChunk, RagAnswer
from app.services.vector_store_service import VectorStoreService


class RagService:
    def __init__(self, vector_store: Optional[VectorStoreService] = None):
        self._vector_store = vector_store or VectorStoreService()

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """
        Retrieve chunks relevant to the given question.
        Converts VectorStoreService results into RetrievedChunk objects.
        Validates chunk metadata against ChunkMetadata schema.
        """
        if top_k is None:
            top_k = settings.TOP_K

        results = self._vector_store.similarity_search(question, top_k=top_k)

        retrieved_chunks = []
        for res in results:
            payload = res.get("metadata", {})
            
            # Extract metadata fields safely with defaults,
            # because some stored test data may lack required ChunkMetadata fields.
            validated_meta = ChunkMetadata(
                source=payload.get("source", payload.get("filename", "unknown")),
                document_id=payload.get("document_id", res.get("chunk_id", "unknown")),
                chunk_index=payload.get("chunk_index", 0),
            )
            # Keep the original full merged payload as well
            full_meta = dict(payload)
            doc_id = validated_meta.document_id

            # Score/Distance handling: VectorStoreService puts hit.score in 'distance'
            score = res.get("distance", 0.0)

            chunk = RetrievedChunk(
                chunk_id=res.get("chunk_id", ""),
                document_id=doc_id,
                text=res.get("text", ""),
                distance=score,
                metadata=full_meta,
            )
            retrieved_chunks.append(chunk)

        return retrieved_chunks

    def format_citations(self, chunks: List[RetrievedChunk]) -> List[Citation]:
        """
        Format retrieved chunks into Citations.
        Generates source markers like S1, S2, S3.
        """
        citations = []
        for i, chunk in enumerate(chunks):
            source_marker = f"S{i+1}"
            
            # Create a brief snippet for the citation
            text_snippet = chunk.text.strip()
            if len(text_snippet) > 100:
                text_snippet = text_snippet[:100] + "..."

            citations.append(
                Citation(
                    source=source_marker,
                    chunk_id=chunk.chunk_id,
                    text_snippet=text_snippet,
                )
            )
        return citations

    def debug_retrieval(self, question: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Perform a retrieval and return debug information (question, citations, chunks)
        without calling any LLM.
        """
        chunks = self.retrieve(question, top_k=top_k)
        citations = self.format_citations(chunks)

        return {
            "question": question,
            "citations": [c.model_dump() for c in citations],
            "chunks": [c.model_dump() for c in chunks],
        }

    def render_answer_prompt(self, question: str, chunks: List[RetrievedChunk]) -> str:
        """
        Render the answer prompt using Jinja2 template and retrieved chunks.
        """
        prompt_path = settings._PROJECT_ROOT / "app" / "prompts" / "answer.jinja2"
        with open(prompt_path, "r", encoding="utf-8") as f:
            template_str = f.read()

        context_chunks = []
        for i, chunk in enumerate(chunks):
            marker = str(i + 1)
            filename = chunk.metadata.get("source", chunk.metadata.get("filename", "unknown"))
            page = chunk.metadata.get("page_number", chunk.metadata.get("page", "unknown"))
            context_chunks.append({
                "marker": marker,
                "filename": filename,
                "page": page,
                "text": chunk.text
            })

        template = jinja2.Template(template_str)
        return template.render(question=question, chunks=context_chunks)

    def answer(self, question: str, top_k: Optional[int] = None) -> RagAnswer:
        """
        Perform RAG to answer the question: retrieve chunks, build prompt, call LLM.
        """
        chunks = self.retrieve(question, top_k=top_k)
        citations = self.format_citations(chunks)

        if not chunks:
            return RagAnswer(
                question=question,
                answer="I do not have enough information to answer your question.",
                citations=[],
                chunks=[]
            )

        prompt = self.render_answer_prompt(question, chunks)

        # Initialize LLMService on demand to make testing/swapping easier
        from app.services.llm_service import LLMService
        llm_service = LLMService()
        answer_text = llm_service.generate(prompt)

        return RagAnswer(
            question=question,
            answer=answer_text,
            citations=citations,
            chunks=chunks
        )
