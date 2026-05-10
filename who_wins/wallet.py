"""Minimal in-memory virtual-token ledger.

Phase-1 placeholder: the SQLite-backed ledger from DESIGN.md §6 will replace
this, but the public surface (signup / balance / transfer) is the same so
upstream code does not need to change."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

# Allowed transaction kinds (matches DESIGN.md §4.4).
TX_KINDS = frozenset({
    "signup_grant",
    "entry_fee",
    "llm_surcharge",
    "surcharge_refund",
    "prize_payout",
    "refund",
    "admin_adjust",
})


@dataclass
class Transaction:
    user: str
    amount: int
    kind: str
    ref: str = ""
    note: str = ""
    at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class Wallet:
    INITIAL_GRANT = 1000

    def __init__(self) -> None:
        self.balances: dict[str, int] = {}
        self.transactions: list[Transaction] = []

    def signup(self, user: str) -> None:
        if user in self.balances:
            raise ValueError(f"user {user!r} already exists")
        self.balances[user] = 0
        self._post(user, +self.INITIAL_GRANT, "signup_grant", "")

    def balance(self, user: str) -> int:
        return self.balances[user]

    def transfer(
        self,
        user: str,
        amount: int,
        kind: str,
        ref: str = "",
        note: str = "",
    ) -> None:
        if kind not in TX_KINDS:
            raise ValueError(f"unknown tx kind: {kind}")
        if user not in self.balances:
            raise ValueError(f"unknown user: {user}")
        if self.balances[user] + amount < 0:
            raise ValueError(
                f"insufficient balance for {user}: have {self.balances[user]}, need {-amount}"
            )
        self._post(user, amount, kind, ref, note)

    def _post(self, user: str, amount: int, kind: str, ref: str, note: str = "") -> None:
        self.balances[user] = self.balances.get(user, 0) + amount
        self.transactions.append(
            Transaction(user=user, amount=amount, kind=kind, ref=ref, note=note)
        )
