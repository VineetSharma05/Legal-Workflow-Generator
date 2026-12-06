"""
Shared LangChain chat models + structured-output helper.

Every LLM call in the project goes through a model built here; no module talks
to the google-genai or groq SDKs directly. Agent and query-unit calls return a
Pydantic object via `with_structured_output`; nothing parses free text.
Transient API errors (429/5xx) are retried by the provider client (`max_retries`).
"""
from functools import lru_cache
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel

from legal_workflow_generator.config.values import GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY, GROQ_MODEL

T = TypeVar("T", bound=BaseModel)

MAX_RETRIES = 5


class StructuredOutputError(Exception):
    """The model replied, but the reply did not validate against the schema."""


@lru_cache(maxsize=None)
def chat_model(temperature: float | None = None) -> ChatGoogleGenerativeAI:
    temp = 0.0 if temperature is None else temperature
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        max_retries=MAX_RETRIES,
        temperature=temp,
    )


@lru_cache(maxsize=None)
def groq_chat_model(temperature: float = 0.0) -> ChatGroq:
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your .env file to use the groq provider."
        )
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY,
        temperature=temperature,
        max_retries=MAX_RETRIES,
    )


_ROTATING = None


def _rotating_client():
    global _ROTATING
    if _ROTATING is None:
        from legal_workflow_generator.agent.gemini_client import RotatingGeminiClient
        _ROTATING = RotatingGeminiClient()
    return _ROTATING


class _GeminiStructured:
    """Structured output for Gemini through the key-rotating client (agent/gemini_client.py), so these calls get
    the same key rotation, request timeout, run temperature (GEMINI_TEMPERATURE) and usage counting as every other
    Gemini call. A LangChain ChatGoogleGenerativeAI model holds only the first key, so a long run stopped at that
    key's daily quota. Returns the same {"raw", "parsed", "parsing_error"} dict as with_structured_output."""

    def __init__(self, schema: type[T], temperature: float | None = None):
        self.schema, self.temperature = schema, temperature

    def invoke(self, messages):
        system = "\n\n".join(m.content for m in messages if isinstance(m, SystemMessage))
        user = "\n\n".join(m.content for m in messages if not isinstance(m, SystemMessage))
        config = {"response_mime_type": "application/json",
                  "response_json_schema": self.schema.model_json_schema()}
        if system:
            config["system_instruction"] = system
        if self.temperature is not None:
            config["temperature"] = self.temperature
        response = _rotating_client().models.generate_content(model=GEMINI_MODEL, contents=user, config=config)
        raw = response.text or ""
        try:
            return {"raw": raw, "parsed": self.schema.model_validate_json(raw), "parsing_error": None}
        except Exception as e:  # noqa: BLE001
            return {"raw": raw, "parsed": None, "parsing_error": e}


def structured_llm(schema: type[T], temperature: float | None = None, provider: str = "gemini"):
    """Object with .invoke(messages) returning {"raw", "parsed", "parsing_error"} for `schema`."""
    if provider == "groq":
        model = groq_chat_model(0.0 if temperature is None else temperature)
        return model.with_structured_output(schema, method="json_schema", include_raw=True)
    return _GeminiStructured(schema, temperature)


def invoke_structured(llm: Runnable, system: str, user: str) -> BaseModel:
    """
    Call a `structured_llm` runnable and return the parsed object.
    Raises StructuredOutputError on a schema mismatch, so callers can tell a
    malformed reply apart from a genuine negative verdict.
    """
    out = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    if out.get("parsing_error") is not None or out.get("parsed") is None:
        raise StructuredOutputError(str(out.get("parsing_error") or "empty structured response"))
    return out["parsed"]
