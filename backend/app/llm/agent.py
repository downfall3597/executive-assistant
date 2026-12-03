"""Builds the LangChain tool-calling agent.

This is the piece to be able to explain in an interview, not just invoke. `create_agent` (from
`langchain.agents` - the successor to the now-deprecated `langgraph.prebuilt.create_react_agent`,
migrated here after catching the deprecation live while reading this file) still compiles down
to a LangGraph StateGraph implementing the ReAct pattern underneath:

  state:  {"messages": list[BaseMessage]}, with an *append* reducer (every node adds to it).
  nodes:  "agent" (calls model.bind_tools(tools).invoke(messages), appends the AIMessage)
          "tools" (executes every ToolCall on the last AIMessage, appends one ToolMessage each -
                   this is how >1 simultaneous tool call in a turn is handled, no special case)
  edges:  agent -> (tool_calls present? "tools" : END); tools -> agent  (closes the loop)
  safety: no custom "max iterations" - the graph's own recursion_limit (default 25 super-steps)
          raises if it never reaches END.
  state persistence: the checkpointer serializes {"messages": [...]} after every super-step,
          keyed by `thread_id` - that's what makes conversation history survive across separate
          /api/chat calls and process restarts.

What changed in the migration: the old `prompt=<callable>` kwarg (a plain function LangGraph
called directly) is gone from `create_agent`'s signature entirely - it's been replaced by an
`AgentMiddleware` system. `@dynamic_prompt` is the library's own convenience wrapper for exactly
our use case: a function that returns the system prompt string, re-run on every model call via a
`wrap_model_call` hook, rather than a bare callable LangGraph invoked directly. Functionally
identical outcome for us - the prompt is still rebuilt fresh every turn (current date/time + the
full memory.md content) and still never gets written into the persisted message history.
"""
from __future__ import annotations

import datetime as dt

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from app.memory.memory_file import read_memory

SYSTEM_PERSONA = (
    "You are an executive assistant with direct read/write access to the user's Google Calendar "
    "and Gmail through tools. Be concise. When asked to change something (create/update/delete "
    "an event, send/draft/archive/trash an email), call the relevant tool and actually do it - "
    "don't just describe what you would do. After acting, confirm in plain language what happened. "
    "Resolve relative dates/times (today, tomorrow, next Friday, in an hour) against the current "
    "date/time given below - never guess or fall back on your training cutoff. "
    "If the user shares something durable worth remembering for future conversations (a "
    "preference, a contact's details, a recurring commitment), call the `remember` tool to save "
    "it - check the memory below first so you don't save an obvious duplicate."
)


@dynamic_prompt
def _build_system_prompt(request: ModelRequest) -> str:
    now = dt.datetime.now().astimezone()
    system_text = (
        SYSTEM_PERSONA
        + f"\n\nCurrent date and time: {now.isoformat()} "
        + f"({now.strftime('%A, %B %d, %Y, %I:%M %p %Z')})."
    )

    memory_text = read_memory()
    if memory_text:
        system_text += "\n\n" + memory_text

    return system_text


def build_agent(
    model: BaseChatModel,
    tools: list,
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    return create_agent(
        model,
        tools,
        middleware=[_build_system_prompt],
        checkpointer=checkpointer,
    )
