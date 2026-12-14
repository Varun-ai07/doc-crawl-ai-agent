# Doc Crawl AI Agent

Crawl a documentation site, index it on your own machine, and ask questions that are grounded in
the pages it crawled, with the source URL and distance shown next to every answer. A grounding
check refuses answers the retrieved passages do not support. It reduces invented answers; it does
not make them impossible.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-2.1.0-blue)](https://github.com/Varun-ai07/doc-crawl-ai-agent/releases)
[![Tests](https://img.shields.io/badge/tests-offline%20suite-brightgreen)](tests/)
[![Models](https://img.shields.io/badge/models-local%20Ollama-black)](https://ollama.com)

```
crawl -> chunk -> embed -> store
      -> retrieve -> answer
```

One straight line, no agent loop and no tool calling. A question is embedded, the closest
chunks are retrieved, one chat completion turns them into an answer, and a grounding check
discards an answer whose wording is not supported by those chunks. The check is a filter, not a
guarantee: a small model can still use the right words in the wrong arrangement, and the
measurements below show that happening.

![Workflow: crawl, chunk, embed, store, retrieve, reason, answer](flow/workflow.png)

## At a glance

| Component | What it is |
| --- | --- |
| Crawler | bounded-concurrency BFS over one host and path prefix |
| Text extraction | `<main>` or `<article>`, BeautifulSoup |
| Embeddings | `nomic-embed-text` through a local Ollama server |
| Vector store | ChromaDB, persisted to disk |
| Chat model | any Ollama model, `llama3.2` by default |
| Interfaces | CLI and a Streamlit page |
| Python | 3.12 or newer |

Nothing leaves your machine except the HTTP requests to the documentation site you point it at
and the calls to your own Ollama server.

## Quickstart

This README documents build 2.1.0, which is published on the `release/2.1.0` branch. `main` still
holds the earlier version, so clone the branch rather than `main`:

```bash
git clone -b release/2.1.0 https://github.com/Varun-ai07/doc-crawl-ai-agent.git
cd doc-crawl-ai-agent
```

Check that `pyproject.toml` says `version = "2.1.0"` before going further.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

In a second terminal, start Ollama and pull the two models:

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull llama3.2
```

Then:

```bash
python -m doc_crawl_agent check     # is Ollama up, are the models pulled, is there an index?
python -m doc_crawl_agent build     # crawl the docs and build the vector store
python -m doc_crawl_agent query "How do I define a tool for an agent?"
python -m doc_crawl_agent serve     # Streamlit UI on http://localhost:8501
```

The default target is the Pydantic AI documentation at
`https://pydantic.dev/docs/ai/overview/`. To index a different site, change the crawl target
(see [Configuration](#configuration)) or pass it on the command line:

```bash
python -m doc_crawl_agent build \
  --start-url https://fastapi.tiangolo.com/ \
  --max-pages 40
```

`build` is safe to re-run. Chunks are upserted by `<url>::chunk_<n>`, so a rebuild replaces
rows instead of duplicating them. `--reset` starts from an empty collection.

## What it does

- Crawls breadth first, following only links that stay inside the configured host and path.
- Extracts the readable text of each page from its `<main>` or `<article>` element.
- Splits pages into overlapping chunks and keeps the source URL on every chunk.
- Embeds the chunks with a local model and stores them in Chroma on disk.
- Answers from the retrieved chunks, prints each source and its distance, and can print the
  retrieved text verbatim with `--show-evidence`.
- Refuses when the retrieved context does not support the answer (see
  [the grounding check](#the-grounding-check)).
- Ships a Streamlit page for people who would rather not use a terminal.

## Commands

| Command | What it does |
| --- | --- |
| `build` | Crawl, chunk, embed, store |
| `query QUESTION` | Retrieve and answer |
| `check` | Preflight report, exit 1 when Ollama or a model is unusable |
| `serve` | Streamlit UI, `--port` 8501 by default |

`build` takes `--start-url`, `--max-pages`, `--chunk-size`, `--chunk-overlap`, `--reset` and
`--skip-model-check`. `query` takes `-k/--top-k`, `--json` and `--show-evidence`.

Every subcommand accepts `--persist-dir`, `--collection`, `--embedder {ollama,hashing}`,
`--chat {ollama,stub}`, `--offline`, `--log-level` and `--json-logs`. Use `--json-logs` in a
container: one JSON object per line on stderr, nothing else.

```console
$ python -m doc_crawl_agent query "How do I define a tool for an agent?"
A tool is a function that the agent can call. Register it by passing your functions to
Agent via tools=...

Sources:
  - https://pydantic.dev/docs/ai/core-concepts/tools/ [chunk 4]  (distance 0.2221)
```

## Offline mode

`--offline` swaps in a deterministic hashed bag-of-words embedder and an extractive stub that
returns the best matching passage verbatim. It exercises the whole pipeline with no model
server, and it is what the offline test suite uses.

```bash
python -m doc_crawl_agent build --offline --max-pages 12
python -m doc_crawl_agent query "How do I define a tool for an agent?" --offline
```

It is not a substitute for the real models. Retrieval is keyword matching and answers are
quoted, not generated, and the output says so.

## Configuration

Every setting is an environment variable with the `DOC_CRAWL_` prefix, read from the
environment or a `.env` file. `.env.example` lists all of them with comments.

| Setting | Default |
| --- | --- |
| `START_URL` | `https://pydantic.dev/docs/ai/overview/` |
| `ALLOWED_HOST` | `pydantic.dev` |
| `PATH_PREFIX` | `/docs/ai/` |
| `MAX_PAGES` | `50` |
| `MAX_CONCURRENCY` | `8` |
| `REQUEST_TIMEOUT_S` / `MAX_RETRIES` | `20.0` / `3` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` |
| `PERSIST_DIR` / `COLLECTION_NAME` | `data/chroma` / `documentation` |
| `EMBEDDING_MODEL` / `CHAT_MODEL` | `nomic-embed-text` / `llama3.2` |
| `TOP_K` / `MAX_CHUNKS_PER_SOURCE` | `5` / `2` |
| `MIN_GROUNDING` | `0.5` |
| `MAX_DISTANCE` | `0.0` (disabled) |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` |

`REQUEST_DELAY_S`, `MAX_PAGE_BYTES`, `RETRY_BACKOFF_S`, `EMBED_BATCH_SIZE` and `USER_AGENT` are
in `.env.example` as well.

## How it works

```
crawler/web_crawler.py     BFS, retries, page size cap, per-host politeness
crawler/utils.py           URL normalisation, in-scope test
ingestion/chunking.py      overlapping character chunks that carry the source URL
ingestion/embeddings.py    Ollama embedder, hashing stub, model preflight
vectorstore/               Chroma collection wrapper (upsert, count, query)
agent/doc_agent.py         prompt building, grounding check, Ollama and stub chat
pipeline.py                build_index() and ask()
```

Pages that fail are logged with a reason and skipped, not retried forever. A 404, a PDF or an
oversized page is not retried; a 503 is retried up to `MAX_RETRIES` with backoff; a redirect
loop and a timeout are given up after the retry budget.

### The grounding check

After the model replies, the share of the answer's content words that appear in the retrieved
context is measured. Below `MIN_GROUNDING` the answer is replaced with
"I could not find the answer in the documentation." Measured on the Pydantic AI corpus, a
correct overview answer scored 0.96 and a model-invented refund policy scored 0.25 and was
refused.

The check is deliberately conservative. It cannot catch a plausible but wrong API name: a small
model can use the right words in the wrong arrangement and still pass. Read `--show-evidence`
when the detail matters.

`MAX_DISTANCE` is off by default on purpose. On this corpus, an out-of-scope question
("capital of France", 0.26) scores as close as a real one (0.29), so a distance threshold does
not separate them. Do not expect it to.

## What was measured

Eleven scenarios over three documentation sources on one CPU with 2 GB of RAM, using real
Ollama 0.40.22, `nomic-embed-text` and `qwen2.5:0.5b`. No stubs in the model path.

| Situation | Result |
| --- | --- |
| Pydantic AI docs, 2902 chunks: how do I define a tool for an agent? | correct answer, top source at 0.222 |
| pydantic.dev/docs/ai: refund policy the docs do not cover | refused, grounding 0.33 |
| fastapi.tiangolo.com, 8 pages: what is FastAPI? | partial, see known defects |
| fastapi.tiangolo.com: how do I declare a path parameter? | refused, the page was outside the crawl |
| local site, 5 failure modes: adverse crawl | 3 pages kept, every failure logged, no retry storms |
| local site: what is a widget? | right page on top at 0.324, model answer invented, guard refused it |
| dead Ollama port | clear error, exit 1 |
| models pulled, chat model missing | `missing llama3.2`, exit 1 |
| empty index, query with no index | refuses correctly, the log line misnames the cause |
| `--chunk-overlap` equal to `--chunk-size` | validation message, exit 2 |
| docs.python.org, a Sphinx site | 0 characters extracted, see known defects |

Indexing speed on this machine: 326 chunks in about 90 seconds, 2836 chunks in about 7.5
minutes.

Model size is the real ceiling. `qwen2.5:0.5b` runs; `qwen2.5:1.5b` is killed for memory on a
2 GB box. The 0.5B model answers simple questions well and rephrases API details unreliably.

## Tests

```bash
pytest                  # offline: no network, no model server
pytest --run-network    # also crawls the live documentation site once
ruff check . && ruff format --check .
```

The offline suite fakes the HTTP layer and uses the hashing embedder, so it runs in about a
second anywhere. The recorded run shipped with this build reports **99 passed, 1 skipped in
3.58 s**; the skip is the live-crawl test. That is a recorded result for build 2.1.0, not a run
made while writing this README.

## Docker

Ollama runs on the host, outside the container.

```bash
docker build -t doc-crawl-agent .

docker run --rm -v "$PWD/data:/app/data" \
  -e DOC_CRAWL_OLLAMA_HOST=http://host.docker.internal:11434 \
  doc-crawl-agent build

docker run --rm -e DOC_CRAWL_OLLAMA_HOST=http://host.docker.internal:11434 \
  doc-crawl-agent query "How do I define a tool for an agent?"
```

The image runs as an unprivileged user and writes the index to `/app/data/chroma`.

## Project layout

```
src/doc_crawl_agent/
  config.py             settings (pydantic-settings)
  models.py             pydantic models passed between stages
  crawler/              BFS crawler and URL helpers
  ingestion/            chunking, Ollama and hashing embedders
  vectorstore/          Chroma wrapper
  agent/                prompt building, grounding check, chat models
  pipeline.py           build_index() and ask()
  cli.py, __main__.py   command line entry point
  ui/streamlit_app.py   Streamlit page
tests/                  offline suite
```

## Known defects

Found in a multi-source verification round against build 2.1.0 and not yet fixed. Listed here
because they change how you should point the tool at a site.

1. **Trailing slashes are dropped before fetching (high).** `normalize_url()` strips the
   trailing slash and the crawler fetches the normalised form. On a site that serves
   `/docs/start/` and 404s on `/docs/start`, the crawl keeps 0 pages. Sites that redirect, like
   pydantic.dev and fastapi.tiangolo.com, hide this. Workaround: check the first `build` log for
   `pages_kept=0` and use a start URL that does not depend on a trailing slash.
2. **Translated copies flood the index (medium).** The crawl follows the language switcher, so
   `/es` and `/ja` copies of a page are indexed next to the English one and can outrank it.
   Workaround: set `PATH_PREFIX` to a subtree that has no translated siblings.
3. **Sphinx sites produce nothing (low, user visible).** `docs.python.org` has no `<main>` or
   `<article>`, so every page extracts 0 characters. Workaround: use a source whose pages have
   a `<main>` or `<article>` block, or add a `div[role=main]` fallback in `content_extractor`.
4. **The empty-index log line misnames the cause (low).** With no index the log says
   "no chunk passed the relevance gate" while the gate is disabled. The answer shown to the user
   is correct.

## Limitations

- Chunking is by characters, so a chunk can start mid-sentence.
- One retrieval pass and one completion. No reranking, no multi-hop, no conversation memory.
- `robots.txt` is not fetched or enforced. Point it only at documentation you may crawl.
- Two URLs that serve the same page are indexed twice, once per URL.
- The Streamlit page has no authentication. Run it locally.
- No incremental crawl: `build` re-crawls from the start URL.

## Troubleshooting

**`check` exits 1 with "ollama unreachable".** Start the server with `ollama serve`, or set
`DOC_CRAWL_OLLAMA_HOST`.

**`check` says `missing llama3.2`.** The server is fine, the model is not pulled:
`ollama pull llama3.2`.

**Build finishes with `pages_kept=0`.** The start URL is out of scope, 404s, or has the trailing
slash problem above. Check `ALLOWED_HOST` and `PATH_PREFIX` first.

**Every answer is a refusal.** `MIN_GROUNDING` is too high for your model, or the crawl did not
cover the page that answers the question. Run `query` with `--show-evidence` to see what was
retrieved.

## Contributing

Issues and pull requests are welcome. Run `pytest` and `ruff check .` before opening a PR; both
must pass offline. Keep the pipeline one line long: a change that adds a second retrieval pass
needs a measured reason in the PR.

## License

MIT. See [LICENSE](LICENSE).

The default corpus is the Pydantic AI documentation, which belongs to Pydantic Services Inc. and
is used here only as a crawl target. Nothing from it is redistributed in this repository.
