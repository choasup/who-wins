"""Core game types: actions, payoff rules, observations."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Action(str, Enum):
    C = "C"
    D = "D"


@dataclass(frozen=True)
class RuleSpec:
    """Iterated-prisoner's-dilemma rule parameters."""
    payoff_cc: int = 3
    payoff_cd: int = 0  # I cooperate, opponent defects
    payoff_dc: int = 5  # I defect, opponent cooperates
    payoff_dd: int = 1
    continuation_prob: float = 0.995
    noise: float = 0.0
    max_rounds: int = 1000

    def payoff(self, me: Action, opp: Action) -> int:
        if me == Action.C and opp == Action.C:
            return self.payoff_cc
        if me == Action.C and opp == Action.D:
            return self.payoff_cd
        if me == Action.D and opp == Action.C:
            return self.payoff_dc
        return self.payoff_dd


@dataclass(frozen=True)
class RoundResult:
    me: Action
    opponent: Action


@dataclass(frozen=True)
class Observation:
    round: int
    history: tuple[RoundResult, ...]
    rules: RuleSpec
