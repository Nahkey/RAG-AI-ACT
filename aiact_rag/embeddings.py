"""
embeddings.py — Turn text into vectors via the vLLM embedding server.

EmbeddingGemma is trained with task prompts: documents and queries get a
different prefix. Using them noticeably improves retrieval quality.
vLLM does not add these automatically, so we add them here. The templates
come from the config (RAG_EMBED_DOCUMENT_TEMPLATE / RAG_EMBED_QUERY_TEMPLATE)
because they belong to the embedding model.

All vectors are L2-normalised, so a dot product = cosine similarity.
"""

from __future__ import annotations

import numpy as np
from openai import OpenAI

from .chunking import Chunk
from .config import Settings


class EmbeddingClient:
    """Thin wrapper around the OpenAI-compatible /v1/embeddings endpoint."""

    def __init__(self, settings: Settings):
        self.model = settings.embed_model
        self.batch_size = settings.embed_batch_size
        self.document_template = settings.embed_document_template
        self.query_template = settings.embed_query_template
        self.client = OpenAI(
            base_url=settings.embed_base_url,
            api_key=settings.embed_api_key,
            timeout=settings.request_timeout,
        )

    # ------------------------------------------------------------------ #
    # Prompt formatting (EmbeddingGemma task prompts)
    # ------------------------------------------------------------------ #
    def format_document(self, chunk: Chunk) -> str:
        title = f"Article {chunk.article_number} - {chunk.article_title}"
        return self.document_template.format(title=title, text=chunk.text)

    def format_query(self, question: str) -> str:
        return self.query_template.format(question=question)

    # ------------------------------------------------------------------ #
    # Core call
    # ------------------------------------------------------------------ #
    def _embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of strings in batches; returns a normalised (n, dim) matrix."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            # Sort by index: the API doesn't strictly guarantee order.
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))

        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def embed_chunks(self, chunks: list[Chunk]) -> np.ndarray:
        """Embed knowledge-base chunks (document side)."""
        return self._embed([self.format_document(c) for c in chunks])

    def embed_query(self, question: str) -> np.ndarray:
        """Embed one user question (query side); returns a 1-D vector."""
        return self._embed([self.format_query(question)])[0]
