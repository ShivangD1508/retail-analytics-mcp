"""Layer 3 guardrails: step budget, result caps, and PII masking."""

from __future__ import annotations

import hashlib
import threading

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


def _hash(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return "pii_" + hashlib.sha256(str(value).encode()).hexdigest()[:10]


def mask_pii(df: pd.DataFrame, pii_columns: frozenset[str]) -> tuple[pd.DataFrame, list[str]]:
    """Replace PII columns with stable hashes. Joins and COUNT DISTINCT still work on the hash."""
    masked = [c for c in df.columns if c.lower() in pii_columns]
    if masked:
        df = df.copy()
        for c in masked:
            df[c] = df[c].map(_hash)
    return df, masked
