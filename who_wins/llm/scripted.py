"""Deterministic transport for tests and offline demos."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .transport import LLMResponse


@dataclass
class _RecordedCall:
    system_prompt: str
    user_message: str
    schema: dict[str, Any]
    max_tokens: int


class ScriptedTransport:
    """Replays a queued sequence of responses (or exceptions to raise)."""

    name = "scripted"

    def __init__(self, script: list[LLMResponse | BaseException]) -> None:
        self._script = list(script)
        self.calls: list[_RecordedCall] = []

    def decide(
        self,
        *,
        system_prompt: str,
        user_message: str,
        schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse:
        self.calls.append(_RecordedCall(system_prompt, user_message, schema, max_tokens))
        if not self._script:
            raise IndexError("ScriptedTransport: ran out of scripted responses")
        next_response = self._script.pop(0)
        if isinstance(next_response, BaseException):
            raise next_response
        return next_response
