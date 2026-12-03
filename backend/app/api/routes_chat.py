"""The /api/chat endpoint.

Memory updates are no longer a separate post-turn step here - the agent itself calls the
`remember` tool (app/llm/tools.py) mid-conversation when it decides something's worth keeping,
which already happens inside `agent.invoke()` below like any other tool call. Simpler than the
previous design (a background-task LLM call re-reading the whole turn after the fact) and more
direct: the same reasoning pass that notices something durable is the one that saves it.
"""
from __future__ import annotations

import logging
import time

from fastapi import APIRouter, HTTPException, Request
from langchain_core.messages import HumanMessage

from app.llm.message_utils import extract_text
from app.models import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    agent = request.app.state.agent
    if agent is None:
        logger.warning("Chat request rejected: Google auth not completed.")
        raise HTTPException(
            status_code=503,
            detail="Google auth not completed - run `python backend/scripts/run_oauth_flow.py`.",
        )

    logger.info("Chat request [%s]: %s", req.conversation_id, req.message)
    started = time.monotonic()

    result = agent.invoke(
        {"messages": [HumanMessage(content=req.message)]},
        config={"configurable": {"thread_id": req.conversation_id}},
    )
    reply_text = extract_text(result["messages"][-1])

    elapsed = time.monotonic() - started
    logger.info("Chat reply [%s] (%.1fs): %s", req.conversation_id, elapsed, reply_text)

    return ChatResponse(reply=reply_text, conversation_id=req.conversation_id)
