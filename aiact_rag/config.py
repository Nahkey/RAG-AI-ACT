"""
config.py — All settings in one place.

Values are read from (highest priority first):
  1. real environment variables   (e.g. `RAG_TOP_K=5 python -m aiact_rag ask ...`)
  2. the project's `.env` file     (copy `.env.example` to `.env` and edit)
  3. the defaults below

Relative paths are resolved against the project root, so the tool works the
same no matter which folder you start it from.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.getenv("RAG_ENV_FILE", PROJECT_ROOT / ".env"))

# override=False: a variable already set in the shell wins over the .env file.
load_dotenv(ENV_FILE, override=False)


# ---------------------------------------------------------------------- #
# Typed readers
# ---------------------------------------------------------------------- #
def _str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _int(name: str, default: int) -> int:
    return int(_str(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(_str(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return _str(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: str) -> Path:
    path = Path(_str(name, default)).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _env(factory):
    """Read the variable when Settings() is created, not when this module is imported."""
    return field(default_factory=factory)


@dataclass(frozen=True)
class Settings:
    # ------------------------------------------------------------------ #
    # Knowledge base locations
    # ------------------------------------------------------------------ #
    articles_dir: Path = _env(lambda: _path("RAG_ARTICLES_DIR", "kennisbank/ai_act"))  # one .md per article
    skills_dir: Path = _env(lambda: _path("RAG_SKILLS_DIR", "kennisbank/skills"))      # instruction files
    index_dir: Path = _env(lambda: _path("RAG_INDEX_DIR", "index"))                    # stored embeddings

    # ------------------------------------------------------------------ #
    # Embedding server (vLLM, OpenAI-compatible /v1/embeddings)
    # ------------------------------------------------------------------ #
    embed_base_url: str = _env(lambda: _str("RAG_EMBED_BASE_URL", "http://vllm-hansken.holmes.nl:8000/v1"))
    embed_model: str = _env(lambda: _str("RAG_EMBED_MODEL", "google/embeddinggemma-300m"))
    embed_api_key: str = _env(lambda: _str("RAG_EMBED_API_KEY", _str("RAG_API_KEY", "EMPTY")))
    embed_batch_size: int = _env(lambda: _int("RAG_EMBED_BATCH_SIZE", 16))
    # Task prompts the embedding model was trained with. These belong to the
    # model: change them together with RAG_EMBED_MODEL.
    # Placeholders: {title} {text} for documents, {question} for queries.
    embed_document_template: str = _env(
        lambda: _str("RAG_EMBED_DOCUMENT_TEMPLATE", "title: {title} | text: {text}")
    )
    embed_query_template: str = _env(
        lambda: _str("RAG_EMBED_QUERY_TEMPLATE", "task: search result | query: {question}")
    )

    # ------------------------------------------------------------------ #
    # Chat / generation server (vLLM, OpenAI-compatible /v1/chat/completions)
    # ------------------------------------------------------------------ #
    llm_base_url: str = _env(lambda: _str("RAG_LLM_BASE_URL", "http://vllm-hansken.holmes.nl:8003/v1"))
    llm_model: str = _env(lambda: _str("RAG_LLM_MODEL", "Qwen/Qwen4-35B-A3B-FP8"))
    llm_api_key: str = _env(lambda: _str("RAG_LLM_API_KEY", _str("RAG_API_KEY", "EMPTY")))
    llm_temperature: float = _env(lambda: _float("RAG_LLM_TEMPERATURE", 0.1))  # low = factual, repeatable
    llm_max_tokens: int = _env(lambda: _int("RAG_LLM_MAX_TOKENS", 4096))
    # Qwen models can "think" before answering. Off by default: faster, and
    # the reasoning never leaks into the answer.
    llm_enable_thinking: bool = _env(lambda: _bool("RAG_LLM_ENABLE_THINKING", False))

    # "auto" = answer in the language of the question; or a fixed language, e.g. "English".
    answer_language: str = _env(lambda: _str("RAG_ANSWER_LANGUAGE", "auto"))

    # Seconds before an HTTP call to either server gives up.
    request_timeout: float = _env(lambda: _float("RAG_REQUEST_TIMEOUT", 120))

    # ------------------------------------------------------------------ #
    # Chunking
    # ------------------------------------------------------------------ #
    # embeddinggemma-300m accepts max 2048 tokens per input. Each article is
    # split into pieces for *embedding*; retrieval still returns whole articles.
    chunk_max_tokens: int = _env(lambda: _int("RAG_CHUNK_MAX_TOKENS", 300))
    # No tokenizer dependency: estimate tokens from characters.
    # Legal text is roughly 3.5-4 chars/token; 3.0 is deliberately conservative.
    chars_per_token: float = _env(lambda: _float("RAG_CHARS_PER_TOKEN", 3.0))

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    top_k_articles: int = _env(lambda: _int("RAG_TOP_K", 3))         # how many articles go into the prompt
    min_score: float = _env(lambda: _float("RAG_MIN_SCORE", 0.25))   # drop weak matches (cosine similarity)


def load_settings() -> Settings:
    """Single entry point so other modules don't instantiate Settings themselves."""
    return Settings()
