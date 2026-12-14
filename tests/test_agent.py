"""Prompt building and answering, with the offline extractive chat model."""

from __future__ import annotations

from doc_crawl_agent.agent.doc_agent import (
    NO_ANSWER,
    SYSTEM_PROMPT,
    ExtractiveChat,
    answer_question,
    build_user_prompt,
    format_context,
    grounding_score,
)
from doc_crawl_agent.models import RetrievedChunk


def _docs() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            url="https://a.test/tools",
            chunk_id=0,
            text="Tools are functions the model can call.",
            distance=0.1,
        ),
        RetrievedChunk(
            url="https://a.test/agents",
            chunk_id=1,
            text="An agent loops until it has an answer.",
            distance=0.4,
        ),
    ]


def test_format_context_numbers_sources_and_keeps_urls() -> None:
    context = format_context(_docs())
    assert "[Source 1]" in context
    assert "URL: https://a.test/tools" in context
    assert "[Source 2]" in context


def test_system_prompt_forbids_answers_outside_context() -> None:
    assert "strictly using the provided documentation context" in SYSTEM_PROMPT
    assert NO_ANSWER in SYSTEM_PROMPT


def test_user_prompt_contains_question_and_context() -> None:
    prompt = build_user_prompt("What is a tool?", _docs())
    assert "Documentation context:" in prompt
    assert "Question:" in prompt
    assert prompt.strip().endswith("What is a tool?")


async def test_answer_question_returns_text_and_sources() -> None:
    answer = await answer_question("What is a tool?", _docs(), ExtractiveChat())

    assert answer.text
    assert len(answer.sources) == 2
    assert answer.sources[0].url == "https://a.test/tools"
    assert answer.sources[0].distance == 0.1


async def test_no_documents_means_no_answer() -> None:
    answer = await answer_question("anything", [], ExtractiveChat())
    assert answer.text == NO_ANSWER
    assert answer.sources == []


async def test_extractive_chat_picks_the_relevant_sentence() -> None:
    prompt = build_user_prompt("What are tools?", _docs())
    reply = await ExtractiveChat().complete(SYSTEM_PROMPT, prompt)

    assert "Tools are functions" in reply
    assert reply.startswith("[stub answer")


async def test_empty_model_reply_falls_back_to_no_answer() -> None:
    class Silent:
        name = "silent"

        async def complete(self, system: str, user: str) -> str:
            return "   "

    answer = await answer_question("q", _docs(), Silent())
    assert answer.text == NO_ANSWER


async def test_chat_model_receives_the_system_prompt() -> None:
    seen: dict[str, str] = {}

    class Recorder:
        name = "recorder"

        async def complete(self, system: str, user: str) -> str:
            seen["system"] = system
            seen["user"] = user
            return "ok"

    await answer_question("What is a tool?", _docs(), Recorder())

    assert seen["system"] == SYSTEM_PROMPT
    assert "What is a tool?" in seen["user"]


def test_grounding_score_separates_quoted_from_invented_text() -> None:
    context = "Tools are functions the model can call. An agent loops until it has an answer."

    assert grounding_score("An agent loops until it has an answer.", context) == 1.0
    assert grounding_score("The subscription is non-refundable.", context) < 0.5


def test_grounding_score_of_a_passage_with_no_content_words() -> None:
    assert grounding_score("It is.", "anything") == 1.0


async def test_invented_answer_is_replaced_with_a_refusal() -> None:
    class Inventor:
        name = "inventor"

        async def complete(self, system: str, user: str) -> str:
            return "Pydantic AI subscriptions are non-refundable and include a yacht."

    answer = await answer_question("Is it refundable?", _docs(), Inventor(), min_grounding=0.5)

    assert answer.text == NO_ANSWER
    assert answer.sources == []


async def test_grounded_answer_survives_the_check() -> None:
    class Quoter:
        name = "quoter"

        async def complete(self, system: str, user: str) -> str:
            return "Tools are functions the model can call [Source 1]."

    answer = await answer_question("What is a tool?", _docs(), Quoter(), min_grounding=0.5)

    assert answer.text.startswith("Tools are functions")
    assert answer.sources


async def test_grounding_check_can_be_disabled() -> None:
    class Inventor:
        name = "inventor"

        async def complete(self, system: str, user: str) -> str:
            return "Entirely invented prose about yachts."

    answer = await answer_question("q", _docs(), Inventor(), min_grounding=0.0)

    assert answer.text == "Entirely invented prose about yachts."
