"""
documents.py — Load the knowledge base from disk.

Two kinds of files:
  * Articles  (kennisbank/ai_act/*.md) -> the legal *evidence*, these get embedded.
  * Skills    (kennisbank/skills/*.md) -> *instructions* for the model, these are
                                           NOT embedded; they go into the system prompt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------- #
# Data classes
# ---------------------------------------------------------------------- #
@dataclass
class Article:
    """One AI Act article = one markdown file."""
    number: int     # e.g. 10
    title: str      # e.g. "Data en datagovernance"
    text: str       # full markdown content
    path: Path

    @property
    def citation(self) -> str:
        return f"Art. {self.number} AI Act"


@dataclass
class Skill:
    """One instruction file for the model."""
    name: str
    text: str
    path: Path


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
_ARTICLE_PREFIX = re.compile(r"^(art(?:ikel|icle)?\.?\s*\d+\s*[-–—:.]?\s*)", re.IGNORECASE)


def _article_number(path: Path, text: str) -> int:
    """Take the article number from the file name (artikel_10.md), else from the text."""
    match = re.search(r"(\d{1,3})", path.stem) or re.search(r"art(?:ikel|icle)?\.?\s*(\d{1,3})", text, re.I)
    if not match:
        raise ValueError(f"Could not find an article number for {path.name}")
    return int(match.group(1))


def _article_title(text: str, fallback: str) -> str:
    """Use the first markdown heading as title, without the 'Artikel N –' prefix."""
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            heading = line.strip().lstrip("#").strip()
            return _ARTICLE_PREFIX.sub("", heading).strip() or heading
    return fallback


# ---------------------------------------------------------------------- #
# Public loaders
# ---------------------------------------------------------------------- #
def load_articles(directory: Path) -> list[Article]:
    """Read every *.md file in `directory` as an Article, sorted by article number."""
    files = sorted(Path(directory).glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md article files found in '{directory}'")

    articles = []
    for path in files:
        text = path.read_text(encoding="utf-8").strip()
        articles.append(
            Article(
                number=_article_number(path, text),
                title=_article_title(text, fallback=path.stem),
                text=text,
                path=path,
            )
        )
    return sorted(articles, key=lambda a: a.number)


def load_skills(directory: Path) -> list[Skill]:
    """Read every *.md file in `directory` as a Skill. A missing folder is allowed."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return [
        Skill(name=p.stem, text=p.read_text(encoding="utf-8").strip(), path=p)
        for p in sorted(directory.glob("*.md"))
    ]
