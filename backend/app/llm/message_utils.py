"""Small helper for a quirk worth knowing about: LangChain's AIMessage.content is typed as
`str | list[dict | str]` because not every provider returns plain text. Gemini (via
langchain-google-genai) returns a list of content blocks (e.g. {"type": "text", "text": ...,
"extras": {"signature": ...}}) rather than a bare string, so printing/returning `.content`
directly can leak those blocks. This extracts just the human-readable text, independent of which
provider produced it.
"""
from __future__ import annotations

from langchain_core.messages import BaseMessage


def extract_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)
