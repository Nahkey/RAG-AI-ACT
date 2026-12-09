"""
__main__.py — Command-line interface.

    python -m aiact_rag check                 # test both vLLM servers
    python -m aiact_rag index [--force]       # build / rebuild the embedding index
    python -m aiact_rag retrieve "question"  # show which articles are found (no LLM)
    python -m aiact_rag ask "question"       # full RAG answer
    python -m aiact_rag chat                  # interactive question loop
"""

from __future__ import annotations

import argparse
import sys

from openai import OpenAI

from .config import ENV_FILE, load_settings
from .pipeline import RAGPipeline
from .retriever import RetrievedArticle


def _print_sources(sources: list[RetrievedArticle]) -> None:
    print("\nSources:")
    if not sources:
        print("  (no relevant articles found)")
    for r in sources:
        tag = " [named in question]" if r.explicit else ""
        print(f"  - {r.article.citation:<16} score={r.score:.3f}  {r.article.title}{tag}")
        print(f"      best passage: {r.best_chunk.text[:140].replace(chr(10), ' ')}…")


def cmd_check(_: argparse.Namespace) -> None:
    """Show where the config comes from, then ping both servers and list their models."""
    s = load_settings()
    print(f"Config file: {ENV_FILE} ({'found' if ENV_FILE.exists() else 'not found, using defaults'})")
    print(f"Embedding model: {s.embed_model}   LLM model: {s.llm_model}   thinking: {s.llm_enable_thinking}")
    servers = [("Embedding", s.embed_base_url, s.embed_api_key), ("LLM", s.llm_base_url, s.llm_api_key)]
    for label, url, key in servers:
        try:
            models = OpenAI(base_url=url, api_key=key, timeout=10).models.list()
            print(f"[OK]   {label:<9} {url}  -> {[m.id for m in models.data]}")
        except Exception as exc:  # noqa: BLE001 - show any connection problem
            print(f"[FAIL] {label:<9} {url}  -> {exc}")


def cmd_index(args: argparse.Namespace) -> None:
    pipeline = RAGPipeline()
    store = pipeline.build_index(force=args.force)
    print(f"Index ready: {len(pipeline.articles)} articles, {len(store.chunks)} chunks, "
          f"dim={store.embeddings.shape[1]} -> {pipeline.settings.index_dir}/")
    print(f"Skills loaded: {[s.name for s in pipeline.skills] or 'none'}")


def cmd_retrieve(args: argparse.Namespace) -> None:
    _print_sources(RAGPipeline().retrieve(args.question))


def cmd_ask(args: argparse.Namespace) -> None:
    result = RAGPipeline().ask(args.question)
    print(result.answer)
    _print_sources(result.sources)


def cmd_chat(_: argparse.Namespace) -> None:
    pipeline = RAGPipeline()
    pipeline.build_index()
    print("AI Act assistant — type your question (empty or 'exit' to stop).")
    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"", "exit", "quit"}:
            break
        result = pipeline.ask(question)
        print("\n" + result.answer)
        _print_sources(result.sources)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="aiact_rag", description="RAG assistant for AI Act art. 8-15")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="test connection to both vLLM servers").set_defaults(func=cmd_check)

    p = sub.add_parser("index", help="build the embedding index")
    p.add_argument("--force", action="store_true", help="rebuild even if up to date")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("retrieve", help="show retrieved articles only")
    p.add_argument("question")
    p.set_defaults(func=cmd_retrieve)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    sub.add_parser("chat", help="interactive mode").set_defaults(func=cmd_chat)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
