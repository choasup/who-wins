"""Seven canonical IPD agents from the Axelrod literature."""
from __future__ import annotations

import random as _r
from typing import Any

from ..agent import Agent
from ..types import Action, Observation


class AlwaysCooperate(Agent):
    name = "always-cooperate"
    author = "system"

    def act(self, obs: Observation) -> Action:
        return Action.C


class AlwaysDefect(Agent):
    name = "always-defect"
    author = "system"

    def act(self, obs: Observation) -> Action:
        return Action.D


class TitForTat(Agent):
    name = "tit-for-tat"
    author = "system"

    def act(self, obs: Observation) -> Action:
        return obs.history[-1].opponent if obs.history else Action.C


class TitForTwoTats(Agent):
    name = "tit-for-two-tats"
    author = "system"

    def act(self, obs: Observation) -> Action:
        h = obs.history
        if len(h) >= 2 and h[-1].opponent == Action.D and h[-2].opponent == Action.D:
            return Action.D
        return Action.C


class Grudger(Agent):
    name = "grudger"
    author = "system"

    def setup(self, match_config: dict[str, Any]) -> None:
        self.angry = False

    def act(self, obs: Observation) -> Action:
        if obs.history and obs.history[-1].opponent == Action.D:
            self.angry = True
        return Action.D if getattr(self, "angry", False) else Action.C


class RandomAgent(Agent):
    name = "random"
    author = "system"

    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed
        self._rng = _r.Random(seed)

    def setup(self, match_config: dict[str, Any]) -> None:
        # Re-seed per match for deterministic tournaments when a seed is given.
        match_seed = match_config.get("seed")
        if match_seed is not None:
            self._rng = _r.Random(f"{match_seed}:{self._seed}")
        elif self._seed is not None:
            self._rng = _r.Random(self._seed)

    def act(self, obs: Observation) -> Action:
        return self._rng.choice([Action.C, Action.D])


class Pavlov(Agent):
    """Win-Stay-Lose-Shift: repeat last move on payoff ≥ R, else switch."""
    name = "pavlov"
    author = "system"

    def act(self, obs: Observation) -> Action:
        if not obs.history:
            return Action.C
        last = obs.history[-1]
        win = obs.rules.payoff(last.me, last.opponent) >= obs.rules.payoff_cc
        if win:
            return last.me
        return Action.D if last.me == Action.C else Action.C
