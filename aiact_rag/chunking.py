"""
chunking.py — Split articles into pieces that fit the embedding model.

Why chunk if we retrieve whole articles?
  The embedding model (embeddinggemma-300m) accepts at most 2048 tokens.
  Longer articles would be cut off and their last paragraphs would never be
  found. So each article is split into chunks *for embedding only*; the
  retriever maps chunk hits back to the full article.

Strategy (in order):
  1. Split on numbered paragraphs ("1.", "2.", ...) — the "leden" of an article.
  2. Merge small consecutive paragraphs until the token budget is reached.
  3. A paragraph that is still too long is split on sentences.
  4. A sentence that is still too long is hard-split on characters (rare).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .documents import Article

# Bump when the chunking logic changes, so stored indexes are rebuilt.
CHUNKER_VERSION = "2"


@dataclass
class Chunk:
    """A piece of an article that gets its own embedding."""
    id: str               # e.g. "art10-c2"
    article_number: int
    article_title: str
    position: int         # 0-based order within the article
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------- #
# Splitting helpers
# ---------------------------------------------------------------------- #
def _strip_metadata(text: str) -> str:
    """Drop headings and blockquote lines (Location/Source notes).

    The title is added to each chunk separately. The boilerplate blockquote is
    identical in every article, so embedding it makes every first chunk look
    relevant to almost any question.
    """
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(("#", ">"))
    )


def _split_paragraphs(text: str) -> list[str]:
    """Split on numbered paragraphs; fall back to blank-line blocks."""
    # Matches "1. ..." as well as the bold form "**1.** ..." used in the article files.
    parts = re.split(r"\n(?=\s*(?:\*\*)?\d+\.(?:\*\*)?\s)", text)
    if len(parts) <= 1:
        parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def _split_sentences(text: str) -> list[str]:
    """Simple sentence splitter: break after . ; : followed by whitespace."""
    return [s.strip() for s in re.split(r"(?<=[.;:])\s+", text) if s.strip()]


def _pack(pieces: list[str], max_chars: int, joiner: str) -> list[str]:
    """Greedily merge pieces into groups no longer than max_chars."""
    groups, current = [], ""
    for piece in pieces:
        candidate = f"{current}{joiner}{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                groups.append(current)
            current = piece
    if current:
        groups.append(current)
    return groups


def _fit(text: str, max_chars: int) -> list[str]:
    """Make sure a single paragraph fits; split further if needed."""
    if len(text) <= max_chars:
        return [text]
    sentences = []
    for s in _split_sentences(text):
        # Last resort: hard split of a monster sentence.
        sentences.extend(s[i:i + max_chars] for i in range(0, len(s), max_chars))
    return _pack(sentences, max_chars, joiner=" ")


# ---------------------------------------------------------------------- #
# Public API
# ---------------------------------------------------------------------- #
def chunk_article(article: Article, max_tokens: int, chars_per_token: float) -> list[Chunk]:
    """Split one article into Chunks that fit within `max_tokens`."""
    max_chars = int(max_tokens * chars_per_token)

    paragraphs = []
    for p in _split_paragraphs(_strip_metadata(article.text)):
        paragraphs.extend(_fit(p, max_chars))

    texts = _pack(paragraphs, max_chars, joiner="\n\n")
    return [
        Chunk(
            id=f"art{article.number}-c{i}",
            article_number=article.number,
            article_title=article.title,
            position=i,
            text=t,
        )
        for i, t in enumerate(texts)
    ]


def chunk_articles(articles: list[Article], max_tokens: int, chars_per_token: float) -> list[Chunk]:
    """Chunk every article and return one flat list."""
    return [c for a in articles for c in chunk_article(a, max_tokens, chars_per_token)]
