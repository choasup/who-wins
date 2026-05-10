"""Built-in baseline agents (also used as regression fixtures)."""
from .baseline import (
    AlwaysCooperate,
    AlwaysDefect,
    Grudger,
    Pavlov,
    RandomAgent,
    TitForTat,
    TitForTwoTats,
)
from .llm import LLMAgent

BASELINES = [
    AlwaysCooperate,
    AlwaysDefect,
    TitForTat,
    TitForTwoTats,
    Grudger,
    RandomAgent,
    Pavlov,
]

__all__ = [
    "AlwaysCooperate",
    "AlwaysDefect",
    "Grudger",
    "LLMAgent",
    "Pavlov",
    "RandomAgent",
    "TitForTat",
    "TitForTwoTats",
    "BASELINES",
]
