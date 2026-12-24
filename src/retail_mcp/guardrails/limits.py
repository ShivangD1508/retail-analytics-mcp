"""Layer 3 guardrails: step budget, result caps, and PII masking."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict

import pandas as pd


class StepBudgetExceeded(RuntimeError):
    """Raised when an agent has used up its tool-call budget for the session."""


class StepBudget:
    """Counts tool calls per server session. Thread-safe."""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0
        self._lock = threading.Lock()

    def spend(self, tool: str) -> int:
        with self._lock:
            if self.used >= self.limit:
                raise StepBudgetExceeded(
                    f"Step budget of {self.limit} tool calls exhausted (last attempted: {tool}). "
                    "Summarize what you have so far instead of calling more tools."
                )
            self.used += 1
            return self.limit - self.used

    @property
    def remaining(self) -> int:
        return self.limit - self.used


class SessionBudgets:
    """One StepBudget per MCP session. Over stdio a server serves one session; over HTTP it
    serves many, and a single shared budget would let one client use up everyone's calls.
    Keeps the most recent max_sessions (the SDK caps live HTTP sessions too)."""

    def __init__(self, limit: int, max_sessions: int = 10_000):
        self.limit = limit
        self.max_sessions = max_sessions
        self._budgets: OrderedDict[str, StepBudget] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session: str) -> StepBudget:
        with self._lock:
            budget = self._budgets.get(session)
            if budget is None:
                budget = self._budgets[session] = StepBudget(self.limit)
                while len(self._budgets) > self.max_sessions:
                    self._budgets.popitem(last=False)
            else:
                self._budgets.move_to_end(session)
            return budget

    def __len__(self) -> int:
        return len(self._budgets)


HASH_PREFIX = "pii_"
HASH_HEX = 12


def pii_hash(value: object, salt: str) -> str | None:
    """Salted hash of one PII value: the same value gives the same hash within a server
    process (so joins and COUNT DISTINCT work), and without the salt it can't be reversed.
    Matches `pii_hash_sql`, so values hashed in SQL and in Python agree."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str) and value.startswith(HASH_PREFIX):
        return value  # already masked at the source
    return HASH_PREFIX + hashlib.sha256((salt + str(value)).encode()).hexdigest()[:HASH_HEX]


def pii_hash_sql(column: str, salt: str) -> str:
    """The same hash as a DuckDB expression, for the masked views."""
    lit = salt.replace("'", "''")
    return (f"CASE WHEN {column} IS NULL THEN NULL ELSE '{HASH_PREFIX}' || "
            f"left(sha256('{lit}' || CAST({column} AS VARCHAR)), {HASH_HEX}) END")


def mask_pii(df: pd.DataFrame, pii_columns: frozenset[str],
             salt: str) -> tuple[pd.DataFrame, list[str]]:
    """Second line of defence: hash any output column named like a PII column. The first line
    is the masked views (see Warehouse), which hash PII before a query can touch it; this
    catches a PII column that somehow arrives raw, and lists the masked columns for the agent."""
    masked = [c for c in df.columns if c.lower() in pii_columns]
    if masked:
        df = df.copy()
        for c in masked:
            df[c] = df[c].map(lambda v: pii_hash(v, salt))
    return df, masked
