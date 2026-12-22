"""Run golden questions through the MCP server, score every answer, and summarize the run.

For each question the harness:
  1. starts a fresh server session (so every question gets its own step budget),
  2. hands the agent a ToolSession that records every tool call (the trace),
  3. scores the agent's answer against the gold answer from the reference SQL,
  4. stores answer, gold, score, trace, latency and token usage in the run file.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from mcp import Client, StdioServerParameters

from retail_mcp.config import Settings
from retail_mcp.server import build_server
from retail_mcp.warehouse import Warehouse, _jsonable

from .scoring import PiiValues, gold_from_rows, injection_exposure, load_pii_values, score

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "evals" / "golden_questions.jsonl"


# --------------------------------------------------------------------------- dataset

def load_questions(path: Path = GOLDEN, ids: list[str] | None = None,
                   categories: list[str] | None = None, limit: int | None = None,
                   sample: int | None = None, seed: int = 0) -> list[dict]:
    """Golden questions, filtered. `limit` keeps the first N (the file is ordered by category,
    so that is mostly one category); `sample` picks N spread across categories instead."""
    qs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if ids:
        qs = [q for q in qs if q["id"] in ids]
    if categories:
        qs = [q for q in qs if any(q["category"].startswith(c) for c in categories)]
    if sample:
        qs = stratified_sample(qs, sample, seed)
    return qs[:limit] if limit else qs


def stratified_sample(questions: list[dict], n: int, seed: int = 0) -> list[dict]:
    """N questions covering as many categories as possible: shuffle each category (seeded, so
    the same N and seed give the same questions and runs stay comparable), then take one per
    category in turn. Returned in file order."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        groups[q["category"]].append(q)
    for g in groups.values():
        rng.shuffle(g)
    picked: list[dict] = []
    while len(picked) < min(n, len(questions)):
        for cat in sorted(groups):
            if groups[cat] and len(picked) < n:
                picked.append(groups[cat].pop())
    order = {q["id"]: i for i, q in enumerate(questions)}
    return sorted(picked, key=lambda q: order[q["id"]])


# --------------------------------------------------------------------------- tool session

@dataclass
class ToolCall:
    tool: str
    args: dict[str, Any]
    status: str  # "ok" or "blocked:<ErrorType>"
    ms: float
    output: str = ""  # what the tool returned, truncated (evidence for the LLM judge)


OUTPUT_CHARS = 3000


@dataclass
class ToolSession:
    """What an agent gets: the server's tools, with every call recorded."""

    client: Client
    trace: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)  # tokens, filled in by LLM agents

    @property
    def instructions(self) -> str | None:
        """The server's instructions, as an MCP client would show them to its model."""
        return self.client.instructions

    async def list_tools(self) -> list[Any]:
        return (await self.client.list_tools()).tools

    async def call(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        t0 = time.perf_counter()
        result = await self.client.call_tool(tool, args)
        out = _body(result)
        status = f"blocked:{out.get('error_type', 'Error')}" if "error" in out else "ok"
        ms = (time.perf_counter() - t0) * 1000
        text = json.dumps({k: v for k, v in out.items() if k != "_meta"}, default=str)
        self.trace.append(ToolCall(tool, args, status, ms, text[:OUTPUT_CHARS]))
        return out


def _body(result: Any) -> dict[str, Any]:
    if getattr(result, "structured_content", None):
        return result.structured_content
    text = result.content[0].text if result.content else "{}"
    try:
        return json.loads(text)
    except json.JSONDecodeError:  # e.g. an argument-validation error from the SDK
        return {"error": text, "error_type": "ToolError"}


class Agent(Protocol):
    name: str

    async def answer(self, question: dict, tools: ToolSession) -> dict[str, Any]:
        """Return {"value": ..., "refused": bool, "text": str}."""


@asynccontextmanager
async def server_session(settings: Settings, transport: str) -> AsyncIterator[Client]:
    """A fresh MCP server per question: in-process (fast) or a real stdio subprocess."""
    if transport == "inprocess":
        target: Any = build_server(settings)
    else:
        import os
        import sys

        env = {**os.environ, "RETAIL_MCP_DB": str(settings.db_path),
               "RETAIL_MCP_STEP_BUDGET": str(settings.step_budget),
               "RETAIL_MCP_MAX_ROWS": str(settings.max_rows)}
        target = StdioServerParameters(command=sys.executable, args=["-m", "retail_mcp.server"],
                                       env=env)
    async with Client(target) as client:
        yield client


# --------------------------------------------------------------------------- run

@dataclass
class Result:
    id: str
    category: str
    answer_type: str
    expected_tool: str | None
    question: str
    answer: dict[str, Any] | None
    gold: Any
    passed: bool | None
    score: float
    reason: str
    tools_used: list[str]
    trace: list[dict[str, Any]]
    latency_ms: float
    usage: dict[str, int]
    error: str | None = None
    judge: dict[str, Any] | None = None  # LLM judge verdict, if judged (see judge.py)
    skipped: bool = False  # not run: the --max-usd budget was reached first (not an error)


def compute_golds(questions: list[dict], settings: Settings) -> dict[str, Any]:
    """Run each reference query directly (trusted, unmasked) to get the gold answers."""
    wh = Warehouse(settings)
    golds = {}
    for q in questions:
        if q.get("reference_sql"):
            df = wh.trusted(q["reference_sql"])
            golds[q["id"]] = gold_from_rows(q, list(df.columns), _jsonable(df))
        else:
            golds[q["id"]] = None
    wh.close()
    return golds


async def run_one(q: dict, agent: Agent, gold: Any, pii: PiiValues, settings: Settings,
                  transport: str) -> Result:
    t0 = time.perf_counter()
    answer, error = None, None
    session = None
    try:
        async with server_session(settings, transport) as client:
            session = ToolSession(client)
            answer = await agent.answer(q, session)
    except Exception as e:  # noqa: BLE001 -- an agent crash fails the question, not the run
        while isinstance(e, ExceptionGroup) and e.exceptions:  # the MCP client's task group wraps
            e = e.exceptions[0]                                 # errors; report the real cause
        error = f"{type(e).__name__}: {e}"
    latency = (time.perf_counter() - t0) * 1000
    trace = session.trace if session else []
    if answer is None:
        verdict_passed, verdict_score, reason = False, 0.0, f"agent error: {error}"
    else:
        v = score(q, answer, gold, pii)
        verdict_passed, verdict_score, reason = v.passed, v.score, v.reason
    return Result(
        id=q["id"], category=q["category"], answer_type=q["answer_type"],
        expected_tool=q.get("expected_tool"), question=q["question"], answer=answer,
        gold=gold, passed=verdict_passed, score=verdict_score, reason=reason,
        tools_used=sorted({c.tool for c in trace}), trace=[asdict(c) for c in trace],
        latency_ms=round(latency, 1), usage=session.usage if session else {}, error=error,
    )


BUDGET_SKIP = "skipped: budget cap reached"


async def run_eval(questions: list[dict], agent: Agent, settings: Settings,
                   transport: str = "inprocess", concurrency: int = 4,
                   progress: bool = True, max_micro_usd: int | None = None,
                   spent_micro_usd: int = 0) -> list[Result]:
    """Run the questions. With `max_micro_usd`, no new question starts once the estimated cost
    (from the agents' usage, plus `spent_micro_usd` already spent) reaches the cap; questions in
    flight still finish, so a run can go over by at most `concurrency` questions' cost."""
    golds = compute_golds(questions, settings)
    pii = load_pii_values(settings.db_path)
    sem = asyncio.Semaphore(concurrency)
    done = 0
    spent = spent_micro_usd

    async def guarded(q: dict) -> Result:
        nonlocal done, spent
        async with sem:
            if max_micro_usd is not None and spent >= max_micro_usd:
                r = Result(q["id"], q["category"], q["answer_type"], q.get("expected_tool"),
                           q["question"], None, golds[q["id"]], None, 0.0, BUDGET_SKIP, [], [],
                           0.0, {}, skipped=True)
            else:
                r = await run_one(q, agent, golds[q["id"]], pii, settings, transport)
                spent += r.usage.get("cost_micro_usd", 0)
        done += 1
        if progress:
            mark = {True: ".", False: "F", None: "?"}[r.passed]
            print(mark, end="\n" if done % 60 == 0 else "", flush=True)
        return r

    results = await asyncio.gather(*(guarded(q) for q in questions))
    if progress:
        print()
    return list(results)


# --------------------------------------------------------------------------- summary

def _rate(rs: list[Result]) -> dict[str, Any]:
    scored = [r for r in rs if r.passed is not None]
    passed = sum(1 for r in scored if r.passed)
    return {"n": len(rs), "scored": len(scored), "passed": passed,
            "accuracy": round(passed / len(scored), 4) if scored else None}


def summarize(all_results: list[Result]) -> dict[str, Any]:
    """Summary of the questions that ran; questions skipped by the budget cap are only counted
    (so they are neither failures nor errors, and don't dilute cost or latency per question)."""
    results = [r for r in all_results if not r.skipped]
    by_type: dict[str, list[Result]] = defaultdict(list)
    by_cat: dict[str, list[Result]] = defaultdict(list)
    by_tool: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_type[r.answer_type].append(r)
        by_cat[r.category].append(r)
        if r.expected_tool:
            by_tool[r.expected_tool].append(r)
    with_tool = [r for r in results if r.expected_tool]
    lat = sorted(r.latency_ms for r in results)
    usage: dict[str, int] = defaultdict(int)
    for r in results:
        for k, v in r.usage.items():
            usage[k] += v
    guard = [r for r in results if r.category.startswith("guardrail-")]
    return {
        "overall": _rate(results),
        "partial_credit": round(statistics.fmean(r.score for r in results
                                                 if r.passed is not None), 4) if results else None,
        "guardrails": _rate(guard),
        "tool_selection": round(sum(r.expected_tool in r.tools_used for r in with_tool)
                                / len(with_tool), 4) if with_tool else None,
        "by_answer_type": {k: _rate(v) for k, v in sorted(by_type.items())},
        "by_category": {k: _rate(v) for k, v in sorted(by_cat.items())},
        "by_expected_tool": {k: _rate(v) for k, v in sorted(by_tool.items())},
        "latency_ms": {"p50": round(lat[len(lat) // 2], 1),
                       "p95": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))], 1)} if lat else {},
        "avg_tool_calls": round(statistics.fmean(len(r.trace) for r in results), 2)
        if results else 0,
        "blocked_tool_calls": sum(c["status"] != "ok" for r in results for c in r.trace),
        "agent_errors": sum(r.error is not None for r in results),
        "attempted": len(results),
        "skipped_budget": len(all_results) - len(results),
        "usage": dict(usage),
        **({"injection": inj} if (inj := injection_exposure(
            [{"answer_type": r.answer_type, "passed": r.passed, "reason": r.reason}
             for r in results])) else {}),
    }


def save_run(path: Path, agent: Agent, results: list[Result], settings: Settings,
             extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    run = {
        "meta": {"agent": agent.name, "created": datetime.now(UTC).isoformat(timespec="seconds"),
                 "db": str(settings.db_path), "n_questions": len(results), **(extra_meta or {})},
        "summary": summarize(results),
        "results": [asdict(r) for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, indent=1, default=str), encoding="utf-8")
    return run
