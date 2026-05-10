"""Tournament runner: round-robin pairing on top of the match engine."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations

from .agent import Agent
from .engine import MatchResult, run_match
from .types import RuleSpec


@dataclass
class TournamentResult:
    matches: list[MatchResult] = field(default_factory=list)
    leaderboard: list[tuple[str, int]] = field(default_factory=list)  # (name, total)


def run_round_robin(
    agents: list[Agent],
    rules: RuleSpec,
    *,
    seed: int | None = None,
    match_rounds: int | None = None,
) -> TournamentResult:
    """Round-robin tournament.

    If ``match_rounds`` is given, every match runs exactly that many rounds
    (continuation_prob is forced to 1.0). This is the fair default for ranking,
    since geometric termination otherwise lets some pairs play far longer
    matches than others by luck of the draw.
    """
    names = [a.name for a in agents]
    if len(set(names)) != len(names):
        raise ValueError(f"agent names must be unique: {names}")

    if match_rounds is not None:
        rules = replace(rules, max_rounds=match_rounds, continuation_prob=1.0)

    matches: list[MatchResult] = []
    scores: dict[str, int] = {n: 0 for n in names}
    for i, (a, b) in enumerate(combinations(agents, 2)):
        match_seed = None if seed is None else seed + i
        m = run_match(a, b, rules, seed=match_seed)
        matches.append(m)
        scores[a.name] += m.score_a
        scores[b.name] += m.score_b

    leaderboard = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return TournamentResult(matches=matches, leaderboard=leaderboard)
