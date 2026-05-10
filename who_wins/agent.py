"""Agent base class. Code agents subclass this; LLM agents are wrapped by an
adapter (added in a later phase) that implements the same interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .types import Action, Observation


class Agent(ABC):
    name: str = "agent"
    author: str = "anon"

    def setup(self, match_config: dict[str, Any]) -> None:
        """Called once at the start of each match. Override to reset state."""

    @abstractmethod
    def act(self, obs: Observation) -> Action:
        ...
