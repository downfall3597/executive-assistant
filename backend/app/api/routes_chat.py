"""The /api/chat endpoint: the one place the FastAPI app, the LangGraph agent, and the memory
system all meet.

Per-turn memory refresh runs as a FastAPI BackgroundTask (fire-and-forget after the response is
sent) specifically so a slow extraction LLM call never delays the user-visible reply - this is
the "update memory with every interaction" requirement without paying its latency on every turn.
"""
from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from app.db import connection
from app.llm.message_utils import extract_text
from app.memory.extraction import extract_facts
from app.memory.merge import merge_fact
from app.models import ChatRequest, ChatResponse

router = APIRouter()


def _remember_turn(model: BaseChatModel, user_text: str, assistant_text: str) -> None:
    combined = f"User said: {user_text}\nAssistant replied: {assistant_text}"
    candidates = extract_facts(model, combined)
    if not candidates:
        return
    with connection() as conn:
        for candidate in candidates:
            merge_fact(conn, model, candidate, source="chat", source_ref=None)


@router.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, background_tasks: BackgroundTasks) -> ChatResponse:
    agent = request.app.state.agent
    model = request.app.state.model
    if agent is None:
        raise HTTPException(
            status_code=503,
            detail="Google auth not completed - run `python backend/scripts/run_oauth_flow.py`.",
        )

    result = agent.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        config={"configurable": {"thread_id": req.conversation_id}},
    )
    reply_text = extract_text(result["messages"][-1])

    background_tasks.add_task(_remember_turn, model, req.message, reply_text)

    return ChatResponse(reply=reply_text, conversation_id=req.conversation_id)
