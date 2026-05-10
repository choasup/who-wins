"""LLM-backed agent. The engine's *only* path to any LLM (DESIGN.md §3.1, §3.2).

Provider-specific concerns live in :mod:`who_wins.llm`; this module is
provider-agnostic and works with any :class:`~who_wins.llm.LLMTransport`."""
from __future__ import annotations

from typing import Any

from ..agent import Agent
from ..llm import AnthropicTransport, LLMTransport
from ..types import Action, Observation


_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["C", "D"]},
        "reason": {"type": "string"},
    },
    "required": ["action"],
    "additionalProperties": False,
}

_HISTORY_TAIL = 20


class LLMAgent(Agent):
    """Agent backed by an LLM system prompt.

    Defaults to :class:`AnthropicTransport` (Claude). Pass a different
    transport to use OpenAI / Gemini / etc., or
    :class:`~who_wins.llm.ScriptedTransport` for deterministic tests."""

    def __init__(
        self,
        name: str,
        system_prompt: str,
        *,
        author: str = "anon",
        transport: LLMTransport | None = None,
        on_failure: Action = Action.C,
        max_tokens: int = 256,
    ) -> None:
        self.name = name
        self.author = author
        self.system_prompt = system_prompt
        self.transport = transport if transport is not None else AnthropicTransport()
        self._on_failure = on_failure
        self._max_tokens = max_tokens
        self.violations = 0
        self.last_reason: str = ""
        self.token_usage: dict[str, int] = {}

    def setup(self, match_config: dict[str, Any]) -> None:
        self.violations = 0
        self.last_reason = ""
        self.token_usage = {}

    def act(self, obs: Observation) -> Action:
        try:
            response = self.transport.decide(
                system_prompt=self.system_prompt,
                user_message=self._render_observation(obs),
                schema=_RESPONSE_SCHEMA,
                max_tokens=self._max_tokens,
            )
            for k, v in response.usage.items():
                self.token_usage[k] = self.token_usage.get(k, 0) + v
            self.last_reason = str(response.parsed.get("reason", ""))
            return Action(response.parsed["action"])
        except Exception:
            self.violations += 1
            self.last_reason = "[transport error -> default action]"
            return self._on_failure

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
