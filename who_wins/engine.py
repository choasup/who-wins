"""Match engine: runs a single match between two agents under a RuleSpec."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .agent import Agent
from .types import Action, Observation, RoundResult, RuleSpec


@dataclass
class MatchResult:
    agent_a_name: str
    agent_b_name: str
    rounds: int
    score_a: int
    score_b: int
    log: list[tuple[Action, Action]] = field(default_factory=list)


def _coerce(action: object) -> Action:
    if isinstance(action, Action):
        return action
    if isinstance(action, str) and action in ("C", "D"):
        return Action(action)
    return Action.C  # default-on-illegal


def run_match(
    a: Agent,
    b: Agent,
    rules: RuleSpec,
    *,
    seed: int | None = None,
) -> MatchResult:
    rng = random.Random(seed)
    a.setup({"rules": rules, "seed": seed})
    b.setup({"rules": rules, "seed": seed})

    history_a: list[RoundResult] = []
    history_b: list[RoundResult] = []
    score_a = 0
    score_b = 0
    log: list[tuple[Action, Action]] = []

    round_no = 0
    while round_no < rules.max_rounds:
        obs_a = Observation(round=round_no, history=tuple(history_a), rules=rules)
        obs_b = Observation(round=round_no, history=tuple(history_b), rules=rules)

        action_a = _coerce(a.act(obs_a))
        action_b = _coerce(b.act(obs_b))

        if rules.noise > 0:
            if rng.random() < rules.noise:
                action_a = Action.D if action_a == Action.C else Action.C
            if rng.random() < rules.noise:
                action_b = Action.D if action_b == Action.C else Action.C

        score_a += rules.payoff(action_a, action_b)
        score_b += rules.payoff(action_b, action_a)
        history_a.append(RoundResult(me=action_a, opponent=action_b))
        history_b.append(RoundResult(me=action_b, opponent=action_a))
        log.append((action_a, action_b))

        round_no += 1
        if rng.random() >= rules.continuation_prob:
            break

    return MatchResult(
        agent_a_name=a.name,
        agent_b_name=b.name,
        rounds=round_no,
        score_a=score_a,
        score_b=score_b,
        log=log,
    )
