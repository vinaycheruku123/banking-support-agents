"""LLM access layer: one place that talks to the language model."""
import json
import os
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

DEFAULT_MODEL = "gpt-6-luna"


def model_name() -> str:
    """Name of the model in use, or 'offline-fallback' if none is configured."""
    if os.getenv("OPENAI_API_KEY"):
        return os.getenv("LLM_MODEL", DEFAULT_MODEL)
    return "offline-fallback"


def llm_available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def call_llm(system: str, user: str) -> str:
    """Send one system + user prompt and return the text reply.

    Works with OpenAI, or any OpenAI-compatible server via OPENAI_BASE_URL.
    Raises an exception on failure; each agent decides how to recover.
    """
    if not llm_available():
        raise RuntimeError("OPENAI_API_KEY is not set")
    options = {"model": model_name(), "timeout": 120, "max_retries": 2}
    # Newer OpenAI models accept only their default temperature, so it is opt-in.
    if os.getenv("LLM_TEMPERATURE"):
        options["temperature"] = float(os.environ["LLM_TEMPERATURE"])
    reply = ChatOpenAI(**options).invoke(
        [SystemMessage(content=system), HumanMessage(content=user)]
    )
    return reply.text.strip()


def parse_json(text: str) -> dict:
    """Read the first JSON object in a reply, even if it is wrapped in prose."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model reply: {text[:80]!r}")
    return json.loads(match.group())
