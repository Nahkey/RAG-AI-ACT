"""
vector_store.py — Store chunk embeddings on disk and search them.

The knowledge base is small (7 articles -> a few dozen chunks), so a NumPy
matrix is faster and simpler than a vector database. Files in index/:
  embeddings.npy   (n_chunks, dim) float32, normalised
  chunks.json      chunk metadata + text, same order as the matrix
  manifest.json    fingerprint to detect when the index is out of date
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .chunking import CHUNKER_VERSION, Chunk
from .documents import Article


def fingerprint(
    articles: list[Article], embed_model: str, max_tokens: int, chars_per_token: float, document_template: str
) -> str:
    """Hash of everything that influences the index. Any change -> rebuild."""
    h = hashlib.sha256()
    h.update(f"{CHUNKER_VERSION}|{embed_model}|{max_tokens}|{chars_per_token}|{document_template}".encode())
    for a in articles:
        h.update(a.path.name.encode())
        h.update(a.text.encode())
    return h.hexdigest()[:16]


class VectorStore:
    """In-memory matrix of chunk vectors with save/load and cosine search."""

    def __init__(self, embeddings: np.ndarray, chunks: list[Chunk]):
        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings and chunks must match")
        self.embeddings = embeddings
        self.chunks = chunks

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def search(self, query_vector: np.ndarray) -> list[tuple[Chunk, float]]:
        """Score every chunk against the query; return all, best first."""
        scores = self.embeddings @ query_vector          # cosine similarity (vectors are normalised)
        order = np.argsort(-scores)
        return [(self.chunks[i], float(scores[i])) for i in order]

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, directory: Path, fp: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (directory / "manifest.json").write_text(json.dumps({"fingerprint": fp}), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, expected_fp: str) -> "VectorStore | None":
        """Load the index if it exists and matches the fingerprint; else return None."""
        manifest = directory / "manifest.json"
        if not manifest.exists():
            return None
        if json.loads(manifest.read_text(encoding="utf-8")).get("fingerprint") != expected_fp:
            return None
        embeddings = np.load(directory / "embeddings.npy")
        chunks = [Chunk(**d) for d in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        return cls(embeddings, chunks)
