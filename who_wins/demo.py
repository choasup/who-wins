"""End-to-end demo: signup -> submit -> join -> run -> settle -> publish.

Run with: ``python -m who_wins.demo``

If ``ANTHROPIC_API_KEY`` is set, an LLM agent joins the tournament too.
"""
from __future__ import annotations

import os

from .agents import BASELINES, LLMAgent
from .agents.baseline import RandomAgent
from .tournament import run_round_robin
from .types import RuleSpec
from .wallet import Wallet


LLM_SYSTEM_PROMPT = """\
You are an agent in an iterated prisoner's dilemma tournament. Your goal is the
highest cumulative score across the match. Be cooperative by default — mutual
cooperation is highly profitable — but punish persistent defection. Forgive a
single defection if the opponent returns to cooperation. Never defect first
without a clear reason in the recent history. Always respond with strict JSON.
"""


def _has_llm() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def main() -> None:
    rules = RuleSpec()
    entry_fee = 100
    llm_surcharge = 200  # paid by LLM agents into the ops account
    match_rounds = 200   # fixed-length matches → fair scoring

    agents = []
    for cls in BASELINES:
        agents.append(RandomAgent(seed=42) if cls is RandomAgent else cls())
    if _has_llm():
        agents.append(LLMAgent(
            name="forgiving-llm",
            author="anthropic-haiku",
            system_prompt=LLM_SYSTEM_PROMPT,
        ))

    owners = {a.name: f"{a.name}-owner" for a in agents}

    wallet = Wallet()
    for owner in owners.values():
        wallet.signup(owner)
    wallet.signup("ops")  # operations account funds API costs

    print("=== Spring Cup ===")
    print(f"rules: cc={rules.payoff_cc} cd={rules.payoff_cd} dc={rules.payoff_dc} "
          f"dd={rules.payoff_dd}  match_rounds={match_rounds}  noise={rules.noise}")
    print(f"entry fee: {entry_fee}    llm surcharge: {llm_surcharge}")
    if not _has_llm():
        print("(ANTHROPIC_API_KEY not set — running baseline-only tournament)")
    print()

    pool = 0
    surcharge_total = 0
    print("Joining tournament:")
    for a in agents:
        owner = owners[a.name]
        wallet.transfer(owner, -entry_fee, "entry_fee", ref=f"agent={a.name}")
        pool += entry_fee
        if isinstance(a, LLMAgent):
            wallet.transfer(owner, -llm_surcharge, "llm_surcharge", ref=f"agent={a.name}")
            wallet.transfer("ops", +llm_surcharge, "llm_surcharge", ref=f"agent={a.name}")
            surcharge_total += llm_surcharge
        kind = "llm" if isinstance(a, LLMAgent) else "code"
        print(f"  [{kind}] {a.name:18s}  owner={owner:30s}  balance={wallet.balance(owner)}")
    print(f"prize pool: {pool}    ops account: {wallet.balance('ops')}\n")

    n = len(agents)
    print(f"Running {n*(n-1)//2} round-robin matches ({match_rounds} rounds each)...")
    result = run_round_robin(agents, rules, seed=42, match_rounds=match_rounds)

    print("\nMatch results:")
    for m in result.matches:
        print(f"  {m.agent_a_name:18s} {m.score_a:5d} vs {m.score_b:5d} "
              f"{m.agent_b_name:18s}  rounds={m.rounds}")

    print("\nLeaderboard:")
    for i, (name, score) in enumerate(result.leaderboard, 1):
        marker = "  <- WINNER" if i == 1 else ""
        print(f"  {i}. {name:18s}  total={score}{marker}")

    winner_name, _ = result.leaderboard[0]
    winner_owner = owners[winner_name]
    wallet.transfer(winner_owner, +pool, "prize_payout", ref=f"agent={winner_name}")
    print(f"\nPrize payout: {pool} -> {winner_owner}")

    if _has_llm():
        for a in agents:
            if isinstance(a, LLMAgent):
                u = a.token_usage
                print(f"\nLLM token usage ({a.name}): input={u['input']} "
                      f"output={u['output']} cache_read={u['cache_read']} "
                      f"cache_creation={u['cache_creation']}  violations={a.violations}")

    print("\nFinal balances:")
    for name, owner in owners.items():
        print(f"  {owner:30s}  {wallet.balance(owner)}")
    print(f"  {'ops':30s}  {wallet.balance('ops')}")

    print("\nLedger (last 8):")
    for tx in wallet.transactions[-8:]:
        print(f"  {tx.at.isoformat(timespec='seconds'):26s} {tx.user:30s} "
              f"{tx.amount:+6d}  {tx.kind:18s} {tx.ref}")


if __name__ == "__main__":
    main()
