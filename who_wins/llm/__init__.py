"""LLM provider gateway.

The :class:`LLMTransport` protocol is the single seam between the engine and
any LLM provider. Every implementation lives in its own module so adding a
new provider is just one file plus a re-export here.

Available transports:
  - ``AnthropicTransport``  — Claude via the Anthropic Python SDK
  - ``ScriptedTransport``   — deterministic, for tests and offline demos
  - (future)                — OpenAI, Gemini, etc.
"""
from .anthropic_transport import AnthropicTransport
from .scripted import ScriptedTransport
from .transport import LLMResponse, LLMTransport

__all__ = [
    "AnthropicTransport",
    "LLMResponse",
    "LLMTransport",
    "ScriptedTransport",
]
