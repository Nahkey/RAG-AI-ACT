"""RAG assistant that checks Hansken features against AI Act articles 8-15."""

from .pipeline import RAGAnswer, RAGPipeline

__all__ = ["RAGPipeline", "RAGAnswer"]
