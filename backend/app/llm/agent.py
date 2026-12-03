"""Builds the LangGraph tool-calling agent.

This is the piece to be able to explain in an interview, not just invoke. In short, what
`create_react_agent` compiles is a small StateGraph implementing the ReAct pattern:

  state:  {"messages": list[BaseMessage]}, with an *append* reducer (every node adds to it).
  nodes:  "agent" (calls model.bind_tools(tools).invoke(messages), appends the AIMessage)
          "tools" (executes every ToolCall on the last AIMessage, appends one ToolMessage each -
                   this is how >1 simultaneous tool call in a turn is handled, no special case)
  edges:  agent -> (tool_calls present? "tools" : END); tools -> agent  (closes the loop)
  safety: no custom "max iterations" - LangGraph's own recursion_limit (default 25 super-steps)
          raises if the graph never reaches END.
  state persistence: the checkpointer serializes {"messages": [...]} after every super-step,
          keyed by `thread_id` - that's what makes conversation history survive across separate
          /api/chat calls and process restarts.

`prompt` is a callable, not a static string, specifically so the memory-retrieval context can be
injected fresh on every turn WITHOUT being appended into the persisted message history (which
would otherwise accumulate a duplicate system message every turn).
"""
from __future__ import annotations

import datetime as dt
from typing import Callable, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent

SYSTEM_PERSONA = (
    "You are an executive assistant with direct read/write access to the user's Google Calendar "
    "and Gmail through tools. Be concise. When asked to change something (create/update/delete "
    "an event, send/draft/archive/trash an email), call the relevant tool and actually do it - "
    "don't just describe what you would do. After acting, confirm in plain language what happened. "
    "Resolve relative dates/times (today, tomorrow, next Friday, in an hour) against the current "
    "date/time given below - never guess or fall back on your training cutoff."
)

# Signature: given the latest human message text, return a short string of relevant remembered
# facts (possibly empty). Wired to the real memory store in app/memory/* once that's built (M3);
# None here just means "no memory context available yet."
MemoryContextFn = Optional[Callable[[str], str]]


def build_agent(
    model: BaseChatModel,
    tools: list,
    checkpointer: BaseCheckpointSaver,
    get_memory_context: MemoryContextFn = None,
) -> CompiledStateGraph:
    def build_prompt(state: dict) -> list:
        messages = state["messages"]

        memory_text = ""
        if get_memory_context is not None:
            last_human_text = next(
                (m.content for m in reversed(messages) if m.type == "human"), ""
            )
            if last_human_text:
                memory_text = get_memory_context(last_human_text)

        now = dt.datetime.now().astimezone()
        system_text = (
            SYSTEM_PERSONA
            + f"\n\nCurrent date and time: {now.isoformat()} "
            + f"({now.strftime('%A, %B %d, %Y, %I:%M %p %Z')})."
        )
        if memory_text:
            system_text += (
                "\n\nKnown context remembered from prior emails/events/conversations:\n"
                + memory_text
            )

        return [SystemMessage(content=system_text), *messages]

    return create_react_agent(
        model,
        tools,
        prompt=build_prompt,
        checkpointer=checkpointer,
    )
