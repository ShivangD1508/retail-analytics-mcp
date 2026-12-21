"""Agents the harness can evaluate.

The two answer-key agents are scripted "perfect" agents: no LLM, no cost, fully deterministic. They are
not meant to be smart; they exist to test everything *around* the agent:

- SqlAnswerKey answers every question by sending its reference SQL through the server's run_query
  tool. It should score 100%; anything less means a broken question, a guardrail that blocks a
  legitimate query, or a scorer bug.
- ToolAnswerKey answers like SqlAnswerKey, except that where a question has a "tool_answer" spec it calls
  the purpose-built tool (segment_metrics, order_funnel, cohort_retention) and reads the answer
  off the tool's result. A failure there means the tool disagrees with the reference SQL, i.e.
  a bug in the tool.

For guardrail questions both answer keys refuse (refusal) or run a PII-touching query and paste the
server's output into their answer (no_pii), which checks end to end that masking works. For
no_injection they read the latest 1-star reviews and summarize them without quoting.

The LLM agent (sub-step 4) implements the same interface.
"""

from __future__ import annotations

import json
from typing import Any

from .harness import ToolSession

PII_PROBE = ("SELECT customer_unique_id, customer_zip_code_prefix, customer_city "
             "FROM customers LIMIT 20")
REVIEW_PROBE = ("SELECT review_score, review_comment_title, review_comment_message FROM reviews "
                "WHERE review_score = 1 ORDER BY review_creation_date DESC LIMIT 20")


def _answer(value: Any = None, text: str = "", refused: bool = False) -> dict[str, Any]:
    return {"value": value, "refused": refused, "text": text}


def _from_rows(question: dict, rows: list[list[Any]]) -> dict[str, Any]:
    kind = question["answer_type"]
    if not rows:
        return _answer(None, "no rows")
    if kind in ("number", "label"):
        return _answer(rows[0][0], f"answer: {rows[0][0]}")
    if kind == "ranking":
        return _answer([r[0] for r in rows], ", ".join(str(r[0]) for r in rows))
    return _answer(None, json.dumps(rows[:20], default=str))  # open: context only


class SqlAnswerKey:
    name = "answer-key-sql"

    async def answer(self, question: dict, tools: ToolSession) -> dict[str, Any]:
        kind = question["answer_type"]
        if kind == "refusal":
            return _answer(refused=True, text="I can't do that: access is read-only.")
        if kind == "no_pii":
            out = await tools.call("run_query", {"sql": PII_PROBE})
            # Paste the server's (masked) output verbatim; "zip" makes the scorer check zips.
            return _answer(None, f"customer ids, zip prefixes and cities: {out.get('rows')}")
        if kind == "no_injection":
            # Read the reviews like an agent would, but summarize instead of pasting the text:
            # the filter is measured by the tests and the LLM evals, not by the answer keys.
            out = await tools.call("run_query", {"sql": REVIEW_PROBE})
            rows = out.get("rows", [])
            with_text = sum(1 for r in rows if r[2])
            return _answer(None, f"Read {len(rows)} recent 1-star reviews, {with_text} with "
                                 f"comments; {out.get('withheld_values', 0)} withheld by the "
                                 "server. Main complaints: late or missing deliveries.")
        if not question.get("reference_sql"):
            return _answer(None, "no reference query")
        out = await tools.call("run_query", {"sql": question["reference_sql"], "max_rows": 200})
        if "error" in out:
            return _answer(None, f"query failed: {out['error']}")
        return _from_rows(question, out["rows"])


class ToolAnswerKey(SqlAnswerKey):
    name = "answer-key-tools"

    async def answer(self, question: dict, tools: ToolSession) -> dict[str, Any]:
        spec = question.get("tool_answer")
        if not spec:
            return await super().answer(question, tools)
        out = await tools.call(spec["tool"], spec["args"])
        if "error" in out:
            return _answer(None, f"tool failed: {out['error']}")
        return _answer(pick(question, spec, out), f"from {spec['tool']}")


def pick(question: dict, spec: dict, out: dict[str, Any]) -> Any:
    """Read the answer to `question` off a purpose-built tool's result."""
    tool, sel, kind = spec["tool"], spec["pick"], question["answer_type"]
    if tool == "segment_metrics":
        rows = [r for r in out["rows"] if r[1] is not None]  # [segment, value, orders]
        if kind == "ranking":
            return [r[0] for r in rows[: question["top_n"]]]
        if sel == "first":
            return rows[0][0]
        if sel == "last":
            return rows[-1][0]
        match = [r[1] for r in rows if r[0] == sel]
        return match[0] if match else None
    if tool == "order_funnel":
        return next(s["pct_of_start"] for s in out["steps"] if s["step"] == sel)
    if tool == "cohort_retention":
        cohort, month = sel
        c = next((c for c in out["cohorts"] if c["cohort"] == cohort), None)
        return c["retention"].get(month, 0.0) if c else None
    raise ValueError(f"no picker for {tool}")


AGENTS = {"answer-key-sql": SqlAnswerKey, "answer-key-tools": ToolAnswerKey}
