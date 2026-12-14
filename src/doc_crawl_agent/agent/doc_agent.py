"""Answer a question from retrieved documentation, and nothing else."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ollama import AsyncClient, ResponseError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_exponential_jitter

from doc_crawl_agent.models import Answer, RetrievedChunk, Source

logger = logging.getLogger(__name__)

NO_ANSWER = "I could not find the answer in the documentation."

SYSTEM_PROMPT = f"""You are a documentation expert AI assistant.

Answer user questions strictly using the provided documentation context.

Rules:
- Use only facts stated in the context. Do not use outside knowledge.
- Never invent function names, parameter names, decorators or import paths. If the
  context does not spell out an exact name, describe what it says instead.
- End each claim with the source it came from, like [Source 1].
- Answer in at most three sentences.
- If the answer is not present in the context, say exactly:
"{NO_ANSWER}"
"""


@runtime_checkable
class ChatModel(Protocol):
    """Anything that can answer a system + user prompt."""

    name: str

    async def complete(self, system: str, user: str) -> str:
        """Return the model's reply."""
        ...


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return isinstance(exc, ResponseError) and getattr(exc, "status_code", 0) >= 500


class OllamaChat:
    """Chat completion from a local Ollama server (default model: llama3.2)."""

    def __init__(
        self,
        model: str = "llama3.2",
        host: str = "http://localhost:11434",
        temperature: float = 0.2,
        max_retries: int = 3,
        backoff_s: float = 0.5,
        client: AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.name = f"ollama:{model}"
        self.temperature = temperature
        self.max_retries = max(1, max_retries)
        self.backoff_s = max(backoff_s, 0.01)
        self._client = client or AsyncClient(host=host)

    async def complete(self, system: str, user: str) -> str:
        initial = self.backoff_s
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential_jitter(multiplier=initial, max=initial * 8),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        ):
            with attempt:
                response = await self._client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    options={"temperature": self.temperature},
                )
                return (response.message.content or "").strip()
        raise AssertionError("unreachable")


class ExtractiveChat:
    """Offline stand-in for an LLM: returns the best-matching passage from context.

    It exists so the whole pipeline can be exercised without a model server, and
    it is what ``--chat stub`` uses. It never invents text.
    """

    name = "stub:extractive"

    def __init__(self, max_chars: int = 600) -> None:
        self.max_chars = max_chars

    async def complete(self, system: str, user: str) -> str:
        blocks = _SOURCE_RE.findall(_extract_context(user))
        question = _extract_question(user)
        if not blocks:
            return NO_ANSWER

        words = {word for word in re.findall(r"[a-z0-9_]+", question.lower()) if len(word) > 2}
        url, text = max(blocks, key=lambda block: _score(block[1], words))
        sentences = [piece.strip() for piece in re.split(r"(?<=[.!?])\s+", text) if piece.strip()]
        ranked = sorted(sentences, key=lambda sentence: _score(sentence, words), reverse=True)
        best: list[str] = []
        for sentence in ranked:
            if any(sentence.lower() in picked.lower() for picked in best):
                continue  # skip sentences already covered by a better one
            best.append(sentence)
            if len(best) == 2:
                break
        body = _clip(" ".join(best), self.max_chars)
        if not body:
            return NO_ANSWER
        return f"[stub answer, no LLM: best-matching passage from {url}]\n{body}"


_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "with",
        "on",
        "as",
        "by",
        "from",
        "at",
        "into",
        "over",
        "under",
        "you",
        "your",
        "we",
        "our",
        "they",
        "their",
        "them",
        "he",
        "she",
        "his",
        "her",
        "not",
        "no",
        "if",
        "then",
        "than",
        "so",
        "such",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "which",
        "what",
        "how",
        "when",
        "where",
        "who",
        "whom",
        "why",
        "all",
        "any",
        "each",
        "both",
        "few",
        "more",
        "most",
        "other",
        "some",
        "only",
        "own",
        "same",
        "too",
        "very",
        "just",
        "also",
        "there",
        "here",
        "about",
        "after",
        "before",
        "between",
        "during",
        "through",
        "above",
        "below",
        "up",
        "down",
        "out",
        "off",
        "again",
        "further",
        "once",
        "i",
        "me",
        "my",
        "mine",
        "us",
    }
)


def content_words(text: str) -> set[str]:
    """Distinctive words of a passage: lowercase, four or more letters, no stopwords."""
    return {
        word
        for word in re.findall(r"[a-z0-9_]+", text.lower())
        if len(word) >= 4 and word not in _STOPWORDS
    }


def grounding_score(answer: str, context: str) -> float:
    """Share of the answer's content words that also appear in the context.

    A cheap, deterministic check that the answer is built from what was retrieved.
    It cannot judge truth, only that the words come from the sources.
    """
    answer_words = content_words(answer)
    if not answer_words:
        return 1.0
    return len(answer_words & content_words(context)) / len(answer_words)


def _clip(text: str, limit: int) -> str:
    """Trim to ``limit`` characters at the last sentence or word edge."""
    if len(text) <= limit:
        return text.strip()
    window = text[:limit]
    for separator in (". ", "! ", "? ", "\n", " "):
        cut = window.rfind(separator)
        if cut > limit // 2:
            return window[: cut + 1].strip()
    return window.strip()


def _score(text: str, words: set[str]) -> int:
    lowered = text.lower()
    return sum(word in lowered for word in words)


_SOURCE_RE = re.compile(r"\[Source \d+\]\nURL: (\S+)\n(.*?)(?=\n\n\[Source |\Z)", re.DOTALL)


def _extract_context(prompt: str) -> str:
    match = re.search(r"Documentation context:\s*(.*?)\s*Question:", prompt, re.DOTALL)
    return match.group(1) if match else ""


def _extract_question(prompt: str) -> str:
    match = re.search(r"Question:\s*(.*)$", prompt, re.DOTALL)
    return match.group(1).strip() if match else ""


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Render retrieved chunks as numbered sources the model can cite."""
    blocks: list[str] = []
    for number, chunk in enumerate(chunks, start=1):
        blocks.append(f"[Source {number}]\nURL: {chunk.url}\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """The user turn: context first, then the question."""
    return f"""Documentation context:
{format_context(chunks)}

Question:
{question}
"""


async def answer_question(
    query: str,
    retrieved_docs: Sequence[RetrievedChunk],
    chat: ChatModel,
    min_grounding: float = 0.0,
) -> Answer:
    """Answer ``query`` from ``retrieved_docs`` only, refusing ungrounded output."""
    if not retrieved_docs:
        return Answer(text=NO_ANSWER, sources=[])

    text = (await chat.complete(SYSTEM_PROMPT, build_user_prompt(query, retrieved_docs))).strip()
    if not text:
        return Answer(text=NO_ANSWER, sources=[])

    if text != NO_ANSWER and min_grounding > 0:
        context = "\n\n".join(chunk.text for chunk in retrieved_docs)
        score = grounding_score(text, context)
        if score < min_grounding:
            logger.warning(
                "answer rejected as ungrounded",
                extra={"grounding": round(score, 2), "min_grounding": min_grounding},
            )
            return Answer(text=NO_ANSWER, sources=[])

    sources: list[Source] = [chunk.as_source(with_text=True) for chunk in retrieved_docs]
    logger.info("answered question", extra={"sources": len(sources), "chars": len(text)})
    return Answer(text=text, sources=sources)
