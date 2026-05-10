"""Anthropic Claude transport.

Default model is ``claude-haiku-4-5`` (DESIGN.md §3.2). Enforces structured
output via ``output_config.format`` and caches the system prompt segment via
``cache_control: ephemeral``."""
from __future__ import annotations

import json
from typing import Any

from .transport import LLMResponse


class AnthropicTransport:
    def __init__(
        self,
        *,
        model: str = "claude-haiku-4-5",
        client: Any = None,
    ) -> None:
        self.model = model
        self.name = f"anthropic/{model}"
        self._client = client

    def decide(
        self,
        *,
        system_prompt: str,
        user_message: str,
        schema: dict[str, Any],
        max_tokens: int,
    ) -> LLMResponse:
        client = self._client
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
            self._client = client

        response = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=[{
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user_message}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = next(
            b.text for b in response.content if getattr(b, "type", None) == "text"
        )
        parsed = json.loads(text)

        usage_obj = getattr(response, "usage", None)
        if usage_obj is None:
            usage: dict[str, int] = {}
        else:
            usage = {
                "input": getattr(usage_obj, "input_tokens", 0) or 0,
                "output": getattr(usage_obj, "output_tokens", 0) or 0,
                "cache_read": getattr(usage_obj, "cache_read_input_tokens", 0) or 0,
                "cache_creation": getattr(usage_obj, "cache_creation_input_tokens", 0) or 0,
            }
        return LLMResponse(parsed=parsed, usage=usage)
