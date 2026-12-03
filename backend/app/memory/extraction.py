"""Extracts durable facts from a piece of source text (an email, a calendar event, or a chat
turn) using the configured LangChain chat model's structured-output mode - the same model/
provider as the agent, so swapping providers covers this too.
"""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

EXTRACTION_INSTRUCTIONS = (
    "Extract up to 5 durable, useful facts about the user's schedule, relationships, "
    "preferences, or commitments from the text below. Each fact must be self-contained "
    "(no bare pronouns without an antecedent). Skip trivia, greetings, boilerplate, and "
    "anything not worth remembering next week. If there's nothing worth remembering, return "
    "an empty list."
)


class CandidateFact(BaseModel):
    text: str = Field(description="A single durable, self-contained fact.")
    entities: list[str] = Field(
        description="Normalized names/emails/topics this fact is about, used for later retrieval."
    )
    importance: int = Field(
        ge=1, le=5, description="1 = trivial, 5 = critical (e.g. a hard deadline, a VIP contact)."
    )


class CandidateFactList(BaseModel):
    facts: list[CandidateFact] = Field(default_factory=list)


def extract_facts(model: BaseChatModel, source_text: str) -> list[CandidateFact]:
    if not source_text or not source_text.strip():
        return []

    structured_model = model.with_structured_output(CandidateFactList)
    result = structured_model.invoke(
        f"{EXTRACTION_INSTRUCTIONS}\n\n---\n{source_text.strip()}\n---"
    )

    # with_structured_output's return type can be the Pydantic model or a plain dict depending
    # on provider/version - normalize defensively rather than assuming one shape.
    if isinstance(result, CandidateFactList):
        return result.facts
    if isinstance(result, dict):
        return CandidateFactList.model_validate(result).facts
    return []
