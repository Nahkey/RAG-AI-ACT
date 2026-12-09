"""
retriever.py — From a question to the most relevant *articles*.

Steps:
  1. Embed the question.
  2. Score every chunk (cosine similarity).
  3. Aggregate per article: an article's score = its best chunk's score.
  4. Explicit references in the question ("artikel 12", "art. 14") are always
     included and ranked first — no need to rely on embeddings for those.
  5. Return the top-k articles (full text) above a minimum score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .chunking import Chunk
from .documents import Article
from .embeddings import EmbeddingClient
from .vector_store import VectorStore

_ARTICLE_REF = re.compile(r"\bart(?:ikel|icle|\.)?\s*(\d{1,3})\b", re.IGNORECASE)


@dataclass
class RetrievedArticle:
    article: Article
    score: float              # best chunk similarity (1.0+ if explicitly referenced)
    best_chunk: Chunk         # the passage that matched best — handy for debugging/UI
    explicit: bool = False    # True if the user named this article directly


class Retriever:
    def __init__(self, store: VectorStore, embedder: EmbeddingClient, articles: list[Article]):
        self.store = store
        self.embedder = embedder
        self.articles = {a.number: a for a in articles}

    def _explicit_references(self, question: str) -> set[int]:
        """Article numbers mentioned literally in the question that exist in the knowledge base."""
        return {int(n) for n in _ARTICLE_REF.findall(question) if int(n) in self.articles}

    def retrieve(self, question: str, top_k: int, min_score: float) -> list[RetrievedArticle]:
        # 1-2. Embed the question and score all chunks (best first).
        query_vector = self.embedder.embed_query(question)
        ranked_chunks = self.store.search(query_vector)

        # 3. Keep the best chunk per article (first occurrence = highest score).
        best_per_article: dict[int, tuple[Chunk, float]] = {}
        for chunk, score in ranked_chunks:
            best_per_article.setdefault(chunk.article_number, (chunk, score))

        # 4. Build results; explicit references get a boost so they rank first.
        explicit = self._explicit_references(question)
        results = []
        for number, (chunk, score) in best_per_article.items():
            is_explicit = number in explicit
            results.append(
                RetrievedArticle(
                    article=self.articles[number],
                    score=score + (1.0 if is_explicit else 0.0),
                    best_chunk=chunk,
                    explicit=is_explicit,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)

        # 5. Top-k, dropping weak matches (explicit references are always kept).
        return [r for r in results[:top_k] if r.explicit or r.score >= min_score]
