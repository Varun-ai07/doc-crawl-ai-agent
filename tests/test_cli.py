"""CLI surface: parsing, output, exit codes. No network, no model server."""

from __future__ import annotations

import json

import pytest

from doc_crawl_agent import cli
from doc_crawl_agent.ingestion.embeddings import (
    OllamaModelMissingError,
    OllamaUnavailableError,
)
from doc_crawl_agent.models import Answer, BuildResult, Source


def test_parser_defaults() -> None:
    args = cli.build_parser().parse_args(["query", "what is a tool?"])
    assert args.command == "query"
    assert args.question == "what is a tool?"
    assert args.embedder == "ollama"
    assert args.offline is False


def test_offline_flag_selects_both_stubs() -> None:
    args = cli.build_parser().parse_args(["build", "--offline"])
    assert cli._embedder_kind(args) == "hashing"
    assert cli._chat_kind(args) == "stub"


def test_version_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.build_parser().parse_args(["--version"])
    assert exit_info.value.code == 0


def test_query_prints_answer_and_sources(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path) -> None:
    async def fake_ask(question, settings, **kwargs):
        return Answer(
            text="A tool is a function the model can call.",
            sources=[Source(url="https://a.test/tools", chunk_id=2, distance=0.12)],
        )

    monkeypatch.setattr(cli, "ask", fake_ask)

    code = cli.main(
        ["query", "what is a tool?", "--offline", "--persist-dir", str(tmp_path / "store")]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "A tool is a function" in out
    assert "https://a.test/tools [chunk 2]" in out


def test_query_json_output(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path) -> None:
    async def fake_ask(question, settings, **kwargs):
        return Answer(text="ok", sources=[Source(url="https://a.test/x", chunk_id=0)])

    monkeypatch.setattr(cli, "ask", fake_ask)

    cli.main(["query", "q", "--offline", "--json", "--persist-dir", str(tmp_path / "store")])

    payload = json.loads(capsys.readouterr().out)
    assert payload["text"] == "ok"
    assert payload["sources"][0]["url"] == "https://a.test/x"


def test_build_reports_counts(monkeypatch: pytest.MonkeyPatch, capsys, tmp_path) -> None:
    async def fake_build(settings, **kwargs):
        return BuildResult(
            pages=3,
            chunks=12,
            stored=12,
            persist_dir=str(tmp_path / "chroma"),
            collection="documentation",
        )

    monkeypatch.setattr(cli, "build_index", fake_build)

    code = cli.main(["build", "--offline", "--persist-dir", str(tmp_path / "chroma")])

    out = capsys.readouterr().out
    assert code == 0
    assert "indexed 12 chunks from 3 pages" in out


def test_check_reports_unreachable_ollama(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    async def unreachable(*args, **kwargs):
        raise OllamaUnavailableError("cannot reach Ollama at http://localhost:11434")

    monkeypatch.setattr(cli, "check_ollama", unreachable)

    code = cli.main(["check", "--json", "--persist-dir", str(tmp_path / "chroma")])

    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["ollama"] == "unreachable"
    assert "cannot reach Ollama" in payload["ollama_error"]


def test_bad_settings_are_reported_without_a_traceback(capsys) -> None:
    code = cli.main(["build", "--offline", "--chunk-size", "100", "--chunk-overlap", "100"])

    assert code == 2
    assert "chunk_overlap" in capsys.readouterr().err


def test_check_distinguishes_a_missing_model_from_an_unreachable_server(
    monkeypatch: pytest.MonkeyPatch, capsys, tmp_path
) -> None:
    async def missing_model(*args, **kwargs):
        raise OllamaModelMissingError("http://localhost:11434", ["llama3.2"])

    monkeypatch.setattr(cli, "check_ollama", missing_model)

    code = cli.main(["check", "--json", "--persist-dir", str(tmp_path / "chroma")])

    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["ollama"] == "ok"  # the server answered, so it is reachable
    assert payload["models_missing"] == ["llama3.2"]
