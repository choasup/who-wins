"""Provider-agnostic LLM gateway contract.

A transport accepts a (system_prompt, user_message, schema) triple, asks its
underlying provider to return a JSON object conforming to ``schema``, parses
the response, and reports best-effort token usage. That is the entire surface
the engine depends on — anything provider-specific (auth, structured-output
syntax, streaming, prompt caching) is hidden inside the transport."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class LLMResponse:
    parsed: dict[str, Any]
    usage: dict[str, int] = field(default_factory=dict)


@runtime_checkable
class LLMTransport(Protocol):
    """Single call → single decision.

    Implementations MUST:
      - enforce that the model returns JSON validating against ``schema``
        (using whichever native mechanism the provider offers — JSON schema,
        function calling, response_format, etc.)
      - parse the result and put it in :attr:`LLMResponse.parsed`
      - populate :attr:`LLMResponse.usage` with whatever token-usage keys the
        provider exposes (no normalization required — the agent just sums
        whatever keys appear)
      - raise on any failure; the caller increments a violation counter.
    """

    name: str  # short identifier, e.g. "anthropic/claude-haiku-4-5"

    def decide(
        self,
        *,
        system_prompt: str,
        user_message: str,
        schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse:
        ...
