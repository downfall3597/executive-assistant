"""Returns a LangChain BaseChatModel chosen by provider name.

Why this file exists: every major provider's LangChain chat model class exposes the same
.bind_tools()/.invoke() interface and returns the same AIMessage/.tool_calls shape. So swapping
providers later means adding one branch here (+ installing its langchain-<provider> package) -
nothing else in the app (tools.py, agent.py, the API routes) needs to change.
"""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import settings


def get_chat_model() -> BaseChatModel:
    provider = settings.llm_provider.lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to backend/.env (copy backend/.env.example)."
            )
        # Note: gemini-2.5-flash uses fixed sampling defaults and ignores `temperature` if
        # passed (LangChain would otherwise warn on every call) - omitted deliberately.
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.gemini_api_key,
        )

    # To add another provider: pip install langchain-<provider>, then add a branch here, e.g.
    #
    # if provider == "openai":
    #     from langchain_openai import ChatOpenAI
    #     return ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key)
    #
    # if provider == "anthropic":
    #     from langchain_anthropic import ChatAnthropic
    #     return ChatAnthropic(model=settings.anthropic_model, api_key=settings.anthropic_api_key)

    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")
