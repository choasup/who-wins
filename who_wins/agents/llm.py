"""LLM-backed agent. The engine's *only* path to Claude — code agents are
forbidden from invoking any LLM (DESIGN.md §3.1, §3.2)."""
from __future__ import annotations

import json
from typing import Any, Protocol

from ..agent import Agent
from ..types import Action, Observation


class _MessagesClient(Protocol):
    """Subset of ``anthropic.Anthropic`` we touch — lets tests inject a fake."""
    messages: Any


_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["C", "D"]},
        "reason": {"type": "string"},
    },
    "required": ["action"],
    "additionalProperties": False,
}

_HISTORY_TAIL = 20  # most recent rounds shown to the model verbatim


class LLMAgent(Agent):
    """Agent backed by a Claude system prompt.

    The author submits ``system_prompt``; the engine wraps each round's
    history in a structured user message, asks for a JSON ``{"action", "reason"}``
    via ``output_config.format``, and falls back to ``on_failure`` on any
    parse / API failure (counted in ``self.violations``)."""

    DEFAULT_MODEL = "claude-haiku-4-5"

    def __init__(
        self,
        name: str,
        system_prompt: str,
        *,
        author: str = "anon",
        model: str = DEFAULT_MODEL,
        client: _MessagesClient | None = None,
        on_failure: Action = Action.C,
        max_tokens: int = 256,
    ) -> None:
        self.name = name
        self.author = author
        self.system_prompt = system_prompt
        self.model = model
        self._client = client
        self._on_failure = on_failure
        self._max_tokens = max_tokens
        self.violations = 0
        self.last_reason: str = ""
        self.token_usage: dict[str, int] = {
            "input": 0,
            "output": 0,
            "cache_read": 0,
            "cache_creation": 0,
        }

    def setup(self, match_config: dict[str, Any]) -> None:
        self.violations = 0
        self.last_reason = ""
        self.token_usage = {"input": 0, "output": 0, "cache_read": 0, "cache_creation": 0}
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()

    def act(self, obs: Observation) -> Action:
        user_message = self._render_observation(obs)
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self._max_tokens,
                system=[{
                    "type": "text",
                    "text": self.system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": user_message}],
                output_config={
                    "format": {"type": "json_schema", "schema": _RESPONSE_SCHEMA},
                },
            )
            self._record_usage(response)
            text = next((b.text for b in response.content if getattr(b, "type", None) == "text"), "")
            data = json.loads(text)
            self.last_reason = data.get("reason", "")
            return Action(data["action"])
        except Exception:
            self.violations += 1
            self.last_reason = "[parse/api error -> default action]"
            return self._on_failure

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        self.token_usage["input"] += getattr(usage, "input_tokens", 0) or 0
        self.token_usage["output"] += getattr(usage, "output_tokens", 0) or 0
        self.token_usage["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0
        self.token_usage["cache_creation"] += getattr(usage, "cache_creation_input_tokens", 0) or 0

    def _render_observation(self, obs: Observation) -> str:
        r = obs.rules
        lines = [
            "You are playing the iterated prisoner's dilemma. Each round you choose Cooperate (C) or Defect (D).",
            "Payoff matrix (your payoff, given your move and the opponent's move):",
            f"  CC -> {r.payoff_cc}    CD -> {r.payoff_cd}",
            f"  DC -> {r.payoff_dc}    DD -> {r.payoff_dd}",
            f"Round {obs.round + 1}.",
        ]
        if not obs.history:
            lines.append("No prior rounds — this is the first move of the match.")
        else:
            tail = obs.history[-_HISTORY_TAIL:]
            offset = len(obs.history) - len(tail)
            if offset:
                lines.append(f"({offset} earlier round(s) omitted; showing last {len(tail)}.)")
            else:
                lines.append(f"History so far ({len(tail)} round(s)):")
            for i, rr in enumerate(tail):
                lines.append(f"  round {offset + i + 1}: you={rr.me.value}  opponent={rr.opponent.value}")
        lines.append('Respond with strict JSON: {"action": "C" | "D", "reason": "<short>"}.')
        return "\n".join(lines)
