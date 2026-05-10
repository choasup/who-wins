"""End-to-end demo: signup → submit → join → run → settle → publish.

Run with: ``python -m who_wins.demo``
"""
from __future__ import annotations

from .agents import BASELINES
from .agents.baseline import RandomAgent
from .tournament import run_round_robin
from .types import RuleSpec
from .wallet import Wallet


def main() -> None:
    rules = RuleSpec(continuation_prob=0.995, max_rounds=400)
    entry_fee = 100

    # Each baseline owned by its own (mock) user.
    agents = []
    for cls in BASELINES:
        agents.append(RandomAgent(seed=42) if cls is RandomAgent else cls())
    owners = {a.name: f"{a.name}-owner" for a in agents}

    wallet = Wallet()
    for owner in owners.values():
        wallet.signup(owner)

    print("=== Spring Cup ===")
    print(f"rules: cc={rules.payoff_cc} cd={rules.payoff_cd} dc={rules.payoff_dc} "
          f"dd={rules.payoff_dd} delta={rules.continuation_prob} max_rounds={rules.max_rounds}")
    print(f"entry fee: {entry_fee}\n")

    pool = 0
    print("Joining tournament:")
    for a in agents:
        owner = owners[a.name]
        wallet.transfer(owner, -entry_fee, "entry_fee", ref=f"agent={a.name}")
        pool += entry_fee
        print(f"  {a.name:20s}  owner={owner:30s}  balance={wallet.balance(owner)}")
    print(f"prize pool: {pool}\n")

    n = len(agents)
    print(f"Running {n*(n-1)//2} round-robin matches...")
    result = run_round_robin(agents, rules, seed=42)

    print("\nMatch results:")
    for m in result.matches:
        print(f"  {m.agent_a_name:20s} {m.score_a:5d} vs {m.score_b:5d} "
              f"{m.agent_b_name:20s}  rounds={m.rounds}")

    print("\nLeaderboard:")
    for i, (name, score) in enumerate(result.leaderboard, 1):
        marker = "  <- WINNER" if i == 1 else ""
        print(f"  {i}. {name:20s}  total={score}{marker}")

    winner_name, _ = result.leaderboard[0]
    winner_owner = owners[winner_name]
    wallet.transfer(winner_owner, +pool, "prize_payout", ref=f"agent={winner_name}")
    print(f"\nPrize payout: {pool} -> {winner_owner}")

    print("\nFinal balances:")
    for name, owner in owners.items():
        print(f"  {owner:30s}  {wallet.balance(owner)}")

    print("\nLedger (last 5):")
    for tx in wallet.transactions[-5:]:
        print(f"  {tx.at.isoformat(timespec='seconds'):26s} {tx.user:30s} "
              f"{tx.amount:+6d}  {tx.kind:18s} {tx.ref}")


if __name__ == "__main__":
    main()
