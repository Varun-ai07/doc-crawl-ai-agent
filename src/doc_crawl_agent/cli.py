"""Command line entry point: build, query, check, serve."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from doc_crawl_agent import __version__
from doc_crawl_agent.config import Settings
from doc_crawl_agent.ingestion.embeddings import (
    OllamaModelMissingError,
    OllamaUnavailableError,
    check_ollama,
)
from doc_crawl_agent.logging_setup import configure_logging
from doc_crawl_agent.pipeline import ask, build_index, make_chat, make_embedder, open_store

logger = logging.getLogger("doc_crawl_agent.cli")

UI_SCRIPT = Path(__file__).parent / "ui" / "streamlit_app.py"


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--persist-dir", type=Path, help="vector store directory")
    parser.add_argument("--collection", help="Chroma collection name")
    parser.add_argument("--embedder", choices=["ollama", "hashing"], default="ollama")
    parser.add_argument("--chat", choices=["ollama", "stub"], default="ollama")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="shorthand for --embedder hashing --chat stub (no model server needed)",
    )
    parser.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING, ERROR")
    parser.add_argument("--json-logs", action="store_true", help="one JSON object per log line")


def build_parser() -> argparse.ArgumentParser:
    """The full CLI."""
    parser = argparse.ArgumentParser(
        prog="doc-crawl",
        description="Crawl documentation, index it locally, and answer questions from it.",
    )
    parser.add_argument("--version", action="version", version=f"doc-crawl-agent {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="crawl the docs and (re)build the vector store")
    _common(build)
    build.add_argument("--start-url", help="page to start crawling from")
    build.add_argument("--max-pages", type=int, help="stop after this many pages")
    build.add_argument("--chunk-size", type=int, help="characters per chunk")
    build.add_argument("--chunk-overlap", type=int, help="overlapping characters between chunks")
    build.add_argument("--reset", action="store_true", help="drop the collection first")
    build.add_argument(
        "--skip-model-check", action="store_true", help="do not preflight the Ollama models"
    )

    query = sub.add_parser("query", help="ask a question about the indexed docs")
    _common(query)
    query.add_argument("question", help="the question to ask")
    query.add_argument("-k", "--top-k", type=int, help="how many chunks to retrieve")
    query.add_argument("--json", action="store_true", help="print the answer as JSON")
    query.add_argument(
        "--show-evidence",
        action="store_true",
        help="also print the retrieved text behind the top source, verbatim",
    )

    check = sub.add_parser("check", help="preflight: Ollama, models, and the local index")
    _common(check)
    check.add_argument("--json", action="store_true", help="print the report as JSON")

    serve = sub.add_parser("serve", help="run the Streamlit UI")
    _common(serve)
    serve.add_argument("--port", type=int, default=8501)
    return parser


def _settings_from(args: argparse.Namespace, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        key: value
        for key, value in {
            "persist_dir": args.persist_dir,
            "collection_name": args.collection,
            "log_level": args.log_level,
        }.items()
        if value is not None
    }
    values.update({key: value for key, value in overrides.items() if value is not None})
    return Settings(**values)


def _embedder_kind(args: argparse.Namespace) -> str:
    return "hashing" if args.offline else args.embedder


def _chat_kind(args: argparse.Namespace) -> str:
    return "stub" if args.offline else args.chat


def _run_build(args: argparse.Namespace) -> int:
    settings = _settings_from(
        args,
        start_url=args.start_url,
        max_pages=args.max_pages,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    embedder_kind = _embedder_kind(args)

    if embedder_kind == "ollama" and not args.skip_model_check:
        asyncio.run(check_ollama(settings.ollama_host, [settings.embedding_model]))

    result = asyncio.run(
        build_index(settings, embedder=make_embedder(settings, embedder_kind), reset=args.reset)
    )
    print(
        f"indexed {result.stored} chunks from {result.pages} pages "
        f"into {result.persist_dir} (collection {result.collection!r})"
    )
    return 0


def _run_query(args: argparse.Namespace) -> int:
    settings = _settings_from(args)
    embedder_kind = _embedder_kind(args)

    if embedder_kind == "ollama":
        asyncio.run(check_ollama(settings.ollama_host, [settings.embedding_model]))

    answer = asyncio.run(
        ask(
            args.question,
            settings,
            embedder=make_embedder(settings, embedder_kind),
            chat=make_chat(settings, _chat_kind(args)),
            k=args.top_k,
        )
    )

    if args.json:
        print(json.dumps(answer.model_dump(), indent=2))
        return 0

    print(answer.text)
    if answer.sources:
        print("\nSources:")
        for source in answer.sources:
            score = "" if source.distance is None else f"  (distance {source.distance:.4f})"
            print(f"  - {source.url} [chunk {source.chunk_id}]{score}")
    if args.show_evidence and answer.sources:
        top = answer.sources[0]
        if top.text:
            print(f"\nEvidence, verbatim from {top.url}:")
            print(f"  {top.text[:600].strip()}")
    return 0


def _run_check(args: argparse.Namespace) -> int:
    settings = _settings_from(args)
    report: dict[str, Any] = {
        "version": __version__,
        "ollama_host": settings.ollama_host,
        "embedding_model": settings.embedding_model,
        "chat_model": settings.chat_model,
        "persist_dir": str(settings.persist_dir),
        "collection": settings.collection_name,
        "ollama": "unreachable",
        "models": [],
        "models_missing": [],
        "indexed_chunks": 0,
    }
    status = 1

    try:
        report["models"] = asyncio.run(
            check_ollama(settings.ollama_host, [settings.embedding_model, settings.chat_model])
        )
        report["ollama"] = "ok"
        status = 0
    except OllamaModelMissingError as exc:
        # The server answered, so it is not unreachable: the models are missing.
        report["ollama"] = "ok"
        report["models_missing"] = exc.missing
        report["ollama_error"] = str(exc)
    except OllamaUnavailableError as exc:
        report["ollama_error"] = str(exc)

    report["indexed_chunks"] = open_store(settings).count

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"doc-crawl-agent {report['version']}")
        print(f"  ollama        {report['ollama']} ({report['ollama_host']})")
        if report.get("ollama_error"):
            print(f"  detail        {report['ollama_error']}")
        print(f"  models        {', '.join(report['models']) or '-'}")
        if report["models_missing"]:
            print(f"  missing       {', '.join(report['models_missing'])}")
        print(f"  index         {report['indexed_chunks']} chunks in {report['persist_dir']}")
    return status


def _run_serve(args: argparse.Namespace) -> int:
    settings = _settings_from(args)
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(UI_SCRIPT),
        "--server.port",
        str(args.port),
    ]
    env = dict(os.environ)
    env["DOC_CRAWL_PERSIST_DIR"] = str(settings.persist_dir)
    env["DOC_CRAWL_COLLECTION_NAME"] = settings.collection_name
    logger.info("starting streamlit", extra={"port": args.port})
    # Fixed argv: our own interpreter running the bundled Streamlit UI.
    return subprocess.call(command, env=env)  # noqa: S603


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    configure_logging(level=args.log_level or "INFO", fmt="json" if args.json_logs else "text")

    handlers = {
        "build": _run_build,
        "query": _run_query,
        "check": _run_check,
        "serve": _run_serve,
    }
    try:
        return handlers[args.command](args)
    except OllamaUnavailableError as exc:
        logger.error("ollama is not usable: %s", exc)
        return 1
    except ValidationError as exc:
        print(f"invalid configuration: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        logger.warning("interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
