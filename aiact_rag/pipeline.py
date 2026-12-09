"""
pipeline.py — Glue: wires all components together.

    RAGPipeline.build_index()  -> load .md files, chunk, embed, save to index/
    RAGPipeline.retrieve(q)    -> relevant articles for a question
    RAGPipeline.ask(q)         -> retrieve + prompt + LLM -> answer with sources
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunking import chunk_articles
from .config import Settings, load_settings
from .documents import load_articles, load_skills
from .embeddings import EmbeddingClient
from .llm import LLMClient
from .prompts import build_system_prompt, build_user_prompt
from .retriever import RetrievedArticle, Retriever
from .vector_store import VectorStore, fingerprint


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[RetrievedArticle]


class RAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()

        # Knowledge base
        self.articles = load_articles(self.settings.articles_dir)
        self.skills = load_skills(self.settings.skills_dir)

        # Model clients
        self.embedder = EmbeddingClient(self.settings)
        self.llm = LLMClient(self.settings)

        # Built lazily: only when first needed (or explicitly via build_index)
        self._retriever: Retriever | None = None

    # ------------------------------------------------------------------ #
    # Indexing
    # ------------------------------------------------------------------ #
    def _fingerprint(self) -> str:
        s = self.settings
        return fingerprint(
            self.articles, s.embed_model, s.chunk_max_tokens, s.chars_per_token, s.embed_document_template
        )

    def build_index(self, force: bool = False) -> VectorStore:
        """Load the stored index if it is up to date, otherwise (re)build it."""
        s, fp = self.settings, self._fingerprint()

        store = None if force else VectorStore.load(s.index_dir, fp)
        if store is None:
            chunks = chunk_articles(self.articles, s.chunk_max_tokens, s.chars_per_token)
            embeddings = self.embedder.embed_chunks(chunks)
            store = VectorStore(embeddings, chunks)
            store.save(s.index_dir, fp)

        self._retriever = Retriever(store, self.embedder, self.articles)
        return store

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self.build_index()
        return self._retriever

    # ------------------------------------------------------------------ #
    # Query
    # ------------------------------------------------------------------ #
    def retrieve(self, question: str) -> list[RetrievedArticle]:
        return self.retriever.retrieve(
            question, top_k=self.settings.top_k_articles, min_score=self.settings.min_score
        )

    def ask(self, question: str) -> RAGAnswer:
        sources = self.retrieve(question)
        answer = self.llm.chat(
            system_prompt=build_system_prompt(self.skills, self.settings.answer_language),
            user_prompt=build_user_prompt(question, sources, self.settings.answer_language),
        )
        return RAGAnswer(question=question, answer=answer, sources=sources)
