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

`prompt` is a callable, not a static string, specifically so the current date/time and the full
memory.md content can be injected fresh on every turn WITHOUT being appended into the persisted
message history (which would otherwise accumulate a duplicate system message every turn).

Memory is intentionally dumb here: `read_memory()` just returns the whole file's content, no
query/retrieval involved (see app/memory/memory_file.py). The model decides itself whether to add
to it, via the `remember` tool in app/llm/tools.py - there's no separate background extraction
step reading over the conversation after the fact.
"""
from __future__ import annotations

import datetime as dt

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent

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


def build_agent(
    model: BaseChatModel,
    tools: list,
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    def build_prompt(state: dict) -> list:
        messages = state["messages"]

        now = dt.datetime.now().astimezone()
        system_text = (
            SYSTEM_PERSONA
            + f"\n\nCurrent date and time: {now.isoformat()} "
            + f"({now.strftime('%A, %B %d, %Y, %I:%M %p %Z')})."
        )

        memory_text = read_memory()
        if memory_text:
            system_text += "\n\n" + memory_text

        return [SystemMessage(content=system_text), *messages]

    return create_react_agent(
        model,
        tools,
        prompt=build_prompt,
        checkpointer=checkpointer,
    )
