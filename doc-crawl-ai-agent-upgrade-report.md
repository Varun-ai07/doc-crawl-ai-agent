# doc-crawl-ai-agent: upgrade report

Repo: `github.com/Varun-ai07/doc-crawl-ai-agent` (single commit history, last touched 7 Jan 2026).
Work done locally at `/downloads/doc-crawl-ai-agent`. Nothing pushed.

## 1. What the project actually does

Read every file (8 Python modules, ~700 lines). It is a **one-shot retrieval-augmented Q&A pipeline
over a crawled documentation site**, not an agent:

1. `crawler/web_crawler.py` — breadth-first crawl of `docs.pydantic.dev/latest/ai/`, following only
   links whose host is `pydantic.dev` and whose path contains `/ai/`. Text comes from the page's
   `<main>` element, pages under 200 characters are dropped.
2. `ingestion/chunking.py` — fixed-size character windows (500 chars, 50 overlap), each tagged with
   its source URL and an index.
3. `ingestion/embeddings.py` — `nomic-embed-text` via `langchain_ollama.OllamaEmbeddings`.
4. `vectorstore/chroma_store.py` — `langchain_community` Chroma wrapper on disk at `data/chroma`.
5. `agent/doc_agent.py` — `llama3.2` via `langchain_ollama.ChatOllama`, one system prompt that forbids
   answering outside the retrieved context, one completion. No tools, no loop, no memory.
6. `ui/streamlit_app.py` — text box, retrieve 5 chunks, show answer plus source URLs.

The README's "agentic documentation intelligence system" and "LLM reasoning" describe a single
prompt with retrieval. Nothing in the code is agentic, and `pydantic-ai` in `requirements.txt` is
never imported.

## 2. Gap list (before any change)

### Critical

| # | Gap | Evidence |
|---|---|---|
| C1 | **The crawl target is dead.** `START_URL = "https://docs.pydantic.dev/latest/ai/"` now redirects to `https://pydantic.dev/docs/validation/latest/ai/`, which returns 404. The pipeline crawls 0 pages and happily builds an empty index. | Ran the original crawler against the live site: `[WARN] Failed to fetch ... 404` then `Crawled 0 pages`. `curl -sIL` confirms the redirect and the 404. The Pydantic AI docs now live at `https://pydantic.dev/docs/ai/` (`ai.pydantic.dev` redirects there, HTTP 200, `<main>` present, 24.8k characters of text). |
| C2 | **The documented UI command cannot work.** `streamlit run src/ui/streamlit_app.py` puts `src/ui` on `sys.path`, but the app imports `from ingestion.embeddings import ...`. There are no `__init__.py` files anywhere, so the only way the imports resolve is `python src/main.py`. | `PYTHONPATH=src/ui python -c "import ingestion"` → `ModuleNotFoundError: No module named 'ingestion'`. `find src -name __init__.py` → 0. |
| C3 | **Every chunk is embedded twice and the first result is discarded.** `embed_chunks()` embeds all chunks through Ollama, then `ingest_embeddings()` throws those vectors away and calls `Chroma.add_texts()`, which embeds the same text again. The `embedding` field is never read. | Code: `embeddings.py:52` `embedding_model.embed_documents(texts)` → `chroma_store.py:74` `vectorstore.add_texts(texts=documents, ...)`. Doubles embedding time on a local model. |

### High

| # | Gap | Evidence |
|---|---|---|
| H1 | **Unpinned dependencies pull 198 packages, most of them unused.** `requirements.txt` has no versions. It resolves to `torch==2.15.0`, `transformers==5.27.1`, `openai==3.68.0`, `fastapi==0.168.0`, `pydantic-ai==0.8.1`, plus `langchain` meta-package and friends. `openai`, `torch`, `transformers`, `fastapi` and `pydantic-ai` appear nowhere in the source. | `uv pip compile requirements.txt` → 198 resolved packages. `grep -rn "openai\|torch\|transformers\|fastapi\|pydantic_ai" src/` → no hits in Python files. torch alone is a multi-GB download for a project that imports 8 libraries. |
| H2 | **`langchain-community` is sunset.** The vector store is imported from it. | Importing the module prints: `DeprecationWarning: langchain-community is being sunset and is no longer actively maintained` (github.com/langchain-ai/langchain-community/issues/674). The supported path is the standalone `langchain-chroma` package. |
| H3 | **No tests.** Not one. The whole pipeline is unverified. | No `tests/`, no pytest config, no CI. |
| H4 | **No error handling or preflight for the model server.** If Ollama is not running, `main.py` dies with a raw `ConnectionError` traceback from inside `ollama/_client.py`. If the models are not pulled, the failure is equally opaque. | `python src/main.py` with no Ollama → traceback ending `ConnectionError: Failed to connect to Ollama.` Nothing tells the user to start it or run `ollama pull`. |
| H5 | **The crawler is async but serial, and has no retries.** `crawl()` awaits one `fetch_page()` at a time in a `while` loop. A 429, 500 or timeout kills that page permanently. No configurable timeout, no `User-Agent`, no content-type check, no response size cap. | `web_crawler.py:41-85`: sequential `await fetch_page(session, url)` inside `while queue`. Single `try/except` that logs and drops the page. |
| H6 | **URL normalisation exists but is never called.** `normalize_url()` is defined and unused, so `page/`, `page`, `page#anchor` and `page?utm=x` are four different crawl targets. | `grep -rn normalize_url src/` → definition only. |

### Medium

| # | Gap | Evidence |
|---|---|---|
| M1 | **99 lines of dead code.** `src/crawler/utils.py` is never imported by anything. `AsyncSemaphore`, `gather_with_concurrency`, `normalize_url`, `is_http_url`, `deduplicate_preserve_order`, `chunk_list` are all unused. | Each symbol appears exactly once in the tree: its own definition. |
| M2 | **`print()` instead of logging.** No levels, no timestamps, no structure, no way to run it in a container. | `main.py` and `web_crawler.py` use bare `print`. |
| M3 | **Relative paths depend on the working directory.** `persist_dir="data/chroma"` is resolved against CWD, so `python src/main.py` from the repo root and from `src/` write to different places, and the UI only finds the index if it was started from the same directory. | `main.py:52`, `chroma_store.py:27`, `streamlit_app.py:38`. |
| M4 | **Configuration is hardcoded in three places.** `START_URL`, `MAX_PAGES`, `CHUNK_SIZE`, `CHUNK_OVERLAP` live in `main.py`, the store path is repeated in the UI, and the README repeats all of it. `python-dotenv` is a dependency but no `.env` is ever loaded. | `grep -rn "data/chroma" src/` → 2 copies. No `load_dotenv()` anywhere. |
| M5 | **Chunking produces a duplicate tail and cuts mid-word.** The loop can emit a final chunk made entirely of the overlap, and windows are cut at arbitrary character offsets, so chunks begin and end mid-token. | `chunk_text()` loop: `start = end - overlap` with no "nothing new left" check; slicing is raw `text[start:end]`. |
| M6 | **The Streamlit app crashes instead of explaining.** Models are constructed at import time; if Ollama is down the page errors. No empty-index guard, no scores, no chunk text behind the source URLs. | `streamlit_app.py:33` `load_resources()` runs at module import; `st.write(answer)` with no exception handling. |
| M7 | **`vectorstore.persist()` is a no-op** in current Chroma integrations (Chroma persists on write), so it reads as if persistence needs an explicit call. | `chroma_store.py:82`. |
| M8 | **README does not match reality.** It calls the project "agentic", claims "LLM reasoning", never mentions that the crawler needs a `<main>` block, and never references `flow/workflow.png`, which is in the repo and unreferenced. No tests, Docker or configuration sections. | README vs code. |

### Low

| # | Gap | Evidence |
|---|---|---|
| L1 | No type hints on several public functions; `List`/`Dict`/`Optional` from `typing` instead of builtins; `Dict \| None` needs 3.10+ but no Python version is stated anywhere. | `chunking.py`, `embeddings.py`, `chroma_store.py`. |
| L2 | No `pyproject.toml`, so the package cannot be installed, imported or given a console script. | — |
| L3 | No Dockerfile, no ruff/lint config, no CI. | — |
| L4 | `flow/workflow.png` is 1.8 MB and referenced by nothing. | `grep -rn workflow README.md` → no hits. |

### Secrets

None. No keys, tokens or passwords in the code, and none in any revision of the history
(`git grep` across all commits for `sk-`, `api_key`, `password`, `token` returns nothing). No `.env`
was ever committed.

## 3. What I changed, and why

Kept: the project's identity, the crawl → chunk → embed → store → retrieve → answer pipeline, the
pydantic-AI-docs default target, the Streamlit UI, the MIT license, `flow/workflow.png`.

| Area | Change | Why |
|---|---|---|
| Crawl target | Default is now `https://pydantic.dev/docs/ai/overview/`, scope `pydantic.dev` + `/docs/ai/`, both configurable | C1: the old URL 404s |
| Packaging | `pyproject.toml` (hatchling), `src/doc_crawl_agent/` package with `__init__.py` files, console script `doc-crawl`, `python -m doc_crawl_agent` | C2, L2: imports now work from anywhere, including `streamlit run` |
| Python | 3.12 (`requires-python = ">=3.12"`), built and tested on 3.12.16 | Task target; also unlocks PEP 695 generics used in `crawler/utils.py` |
| Dependencies | Dropped langchain entirely. Direct use of `ollama` 0.6.5 and `chromadb` 1.5.9. Runtime deps: aiohttp, beautifulsoup4, chromadb, ollama, pydantic, pydantic-settings, streamlit, tenacity. Exact pins in `requirements.txt` | H1, H2, C3: langchain was three thin calls, its community package is sunset, and its `add_texts` API is what caused the double embedding. 198 resolved packages → 8 direct deps |
| Embeddings | `OllamaEmbedder` (batched, retried) behind an `Embedder` protocol; vectors are stored, not recomputed. `HashingEmbedder` for offline runs | C3 |
| Vector store | `ChromaStore` on `chromadb.PersistentClient` with cosine space; `upsert` by `<url>::chunk_<n>`, `search`, `count`, `reset` | H2, C3, M7. Re-running an index replaces rows instead of duplicating them |
| Crawler | Wave-based BFS with bounded concurrency (`MAX_CONCURRENCY`, default 8), tenacity retries with exponential backoff + jitter for timeouts/429/5xx, no retry for 404/non-HTML/oversized, `User-Agent`, per-request timeout, response size cap, HTML-only, `normalize_url` now actually used, injectable `fetcher` | H5, H6, M1. Also fixed a real truncation bug: `StreamReader.read(n)` returns early on a chunked gzip body (30k of 215k characters), which silently emptied every page; the body is now assembled with `iter_chunked` |
| Chunking | Windows snap back to a sentence end, then a newline, then a space; the overlap is snapped forward to a word start; the duplicate tail is gone; empty chunks are dropped | M5: chunks no longer start or end mid-word |
| Config | `Settings` (pydantic-settings v2) from `DOC_CRAWL_*` env vars and `.env`, validated (`chunk_overlap < chunk_size`, absolute start URL, path prefix, log level); `.env.example` with every setting | M3, M4 |
| Logging | stdlib logging with a text formatter (extras appended as `key=value`) and a JSON-lines formatter, `--json-logs`, `--log-level` | M2 |
| Errors | `check_ollama()` preflight with an actionable message (`ollama pull ...`), `OllamaUnavailableError`, `check` subcommand, exit codes 0/1/2, per-page fetch failures logged and skipped, extraction errors contained | H4 |
| Models | `OllamaChat` behind a `ChatModel` protocol with retries; `ExtractiveChat` as the offline stub. Same system prompt, same "I could not find the answer" contract | Enables offline tests and key-less runs without inventing features |
| CLI | `build`, `query`, `check`, `serve` with flags for everything in `Settings`; `--offline` selects the hashing embedder + extractive stub | Replaces the hardcoded `main.py`; gives a testable entry point |
| UI | Package import, sidebar with chunk count and model names, empty-index guidance, scores and chunk previews in the source list, errors shown in the page instead of a traceback | C2, M6 |
| Tests | 90 offline tests (pytest + pytest-asyncio): config, URL helpers, chunking properties, crawler behaviour with a fake fetcher (dedupe, max-pages, retries, permanent vs transient failures), embeddings, store, prompt/answer contract, whole pipeline, CLI, and the Streamlit app rendered headlessly with `AppTest`. One `@pytest.mark.network` live-crawl test, skipped unless `--run-network` | H3 |
| Tooling | ruff (`E,F,W,I,UP,B,SIM,ASYNC,RUF,PERF,S`, line length 100), `ruff format`, `pytest` config with `asyncio_mode=auto` | L3 |
| Docker | `python:3.12-slim`, non-root user, `ENTRYPOINT python -m doc_crawl_agent`, `.dockerignore`, documented `host.docker.internal` for Ollama | L3 |
| README | Rewritten to match the code: what it does, the honest "one retrieval, one completion" description, quickstart, CLI reference, full settings table, offline mode, tests, Docker, layout, limitations | M8 |

Net: 700 lines of app code → 1,628 lines of package code plus 1,182 lines of tests.

## 4. Test output (verbatim)

`doc-crawl-test-output.txt`, produced with `pytest -o addopts="" -v`, `ruff check .` and
`ruff format --check .`. Summary line:

```
======================== 90 passed, 1 skipped in 4.40s =========================
All checks passed!
32 files already formatted
```

The one skipped test is the live-network crawl; it passes with `pytest --run-network`:

```
$ .venv/bin/python -m pytest --run-network -o addopts="" -q
91 passed in 5.47s
```

## 5. Run proof (verbatim)

`doc-crawl-run-proof.txt`. Real network crawl, real chunking, real ChromaDB, real retrieval and
prompt assembly. Stubbed only where a model server would be needed.

**What was stubbed, exactly:** `--offline` swaps `OllamaEmbedder` for `HashingEmbedder` (deterministic
hashed bag-of-words, 256 dims, L2-normalised) and `OllamaChat` for `ExtractiveChat` (returns the
best-matching retrieved sentences verbatim, prefixed with `[stub answer, no LLM: ...]`). Everything
else ran for real: the HTTP crawl of `pydantic.dev`, HTML extraction, chunking, Chroma persistence,
cosine search, prompt construction, citation assembly.

Headline from the run:

```
indexed 977 chunks from 12 pages into data/chroma (collection 'documentation')
```

**What cannot run without a real key/model:** nothing needs an API key — the project is fully local
by design. It needs an Ollama server with `nomic-embed-text` and `llama3.2`. Those two model calls
(embedding and completion) are the only untested-against-a-real-server paths; their request/response
handling is exercised through the protocol seam, and `check_ollama()` gives an actionable error when
the server is absent.

## 6. Found and deliberately left alone

- **No agent framework added.** `pydantic-ai` was in `requirements.txt` but unused. Adding tool
  calling would be inventing a product, so it is removed, not implemented.
- **No reranking, hybrid search, streaming or conversation memory.** None existed; all would be new
  features.
- **`robots.txt` is not fetched or enforced.** I checked it by hand: `pydantic.dev` allows `/` for
  all agents and only disallows its paid `/models/*` endpoints, so the default crawl is fine. Adding
  a robots parser would be new behaviour; the README says to point it only at documentation you may
  crawl.
- **Two URLs that serve the same page are still indexed twice.** `/docs/ai` and `/docs/ai/overview`
  return the same 24.8k characters. A content-hash dedupe would fix it but changes what the crawler
  means by "a page"; it is listed as a known limitation instead.
- **Chunking is still character-based.** Boundaries now snap to sentences and words, but there is no
  token-aware or heading-aware splitting.
- **`flow/workflow.png` is unchanged** and now actually referenced from the README.
- **No CI workflow file.** There is no remote to run it against yet; the ruff and pytest commands are
  in the README instead.
- **The Dockerfile is not build-verified.** No Docker daemon in this environment. The instructions
  are standard `pip install .` in a slim image, but treat the build as unproven.
- **Nothing was pushed.** All work is local on top of `b743eb6`.
