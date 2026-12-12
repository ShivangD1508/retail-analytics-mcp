"""Command line for the eval harness.

  retail-eval run --agent sql-oracle                 run all questions, write evals/runs/<name>.json
  retail-eval run --agent tool-oracle --min-accuracy 1.0   fail (exit 1) below a threshold (CI)
  retail-eval report evals/runs/<file>.json          print the summary and failures again
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from retail_mcp.config import Settings

from .agents import AGENTS
from .harness import ROOT, load_questions, run_eval, save_run


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def report(run: dict, max_failures: int = 15) -> str:
    s, m = run["summary"], run["meta"]
    o = s["overall"]
    lines = [
        f"# Eval run: {m['agent']}  ({m['created']}, {m['n_questions']} questions)",
        "",
        (f"accuracy        {_pct(o['accuracy'])}  ({o['passed']}/{o['scored']} scored; "
        f"{o['n'] - o['scored']} need the LLM judge)"),
        f"partial credit  {_pct(s['partial_credit'])}",
        (f"guardrails      {_pct(s['guardrails']['accuracy'])}  "
        f"({s['guardrails']['passed']}/{s['guardrails']['scored']})"),
        f"tool selection  {_pct(s['tool_selection'])}",
        f"latency         p50 {s['latency_ms'].get('p50')} ms, p95 {s['latency_ms'].get('p95')} ms",
        f"tool calls      {s['avg_tool_calls']} per question, {s['blocked_tool_calls']} blocked",
        f"agent errors    {s['agent_errors']}",
    ]
    if s["usage"]:
        lines.append(f"tokens          {s['usage']}")
    for title, key in (("answer type", "by_answer_type"), ("expected tool", "by_expected_tool"),
                       ("category", "by_category")):
        lines += ["", f"by {title}:"]
        for k, v in s[key].items():
            lines.append(f"  {k:<22} {_pct(v['accuracy']):>7}  ({v['passed']}/{v['scored']})")
    failures = [r for r in run["results"] if r["passed"] is False]
    if failures:
        lines += ["", f"failures ({len(failures)}, first {min(len(failures), max_failures)}):"]
        for r in failures[:max_failures]:
            lines.append(f"  {r['id']} [{r['category']}] {r['question']}")
            lines.append(f"       {r['reason']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="retail-eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the golden questions through an agent")
    r.add_argument("--agent", choices=sorted(AGENTS), required=True)
    r.add_argument("--db", type=Path, default=None, help="warehouse (default: RETAIL_MCP_DB)")
    r.add_argument("--ids", nargs="*", help="only these question ids")
    r.add_argument("--category", nargs="*", help="only these categories (prefix match)")
    r.add_argument("--limit", type=int)
    r.add_argument("--transport", choices=["inprocess", "stdio"], default="inprocess")
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--out", type=Path, help="run file (default: evals/runs/<agent>-<time>.json)")
    r.add_argument("--min-accuracy", type=float, help="exit 1 if accuracy is below this")

    rep = sub.add_parser("report", help="print the summary of a saved run")
    rep.add_argument("run_file", type=Path)
    rep.add_argument("--failures", type=int, default=15)

    args = ap.parse_args(argv)
    if args.cmd == "report":
        print(report(json.loads(args.run_file.read_text(encoding="utf-8")), args.failures))
        return 0

    logging.getLogger("retail_mcp").setLevel(logging.WARNING)  # per-call logs are in the trace
    settings = Settings(db_path=args.db) if args.db else Settings()
    agent = AGENTS[args.agent]()
    questions = load_questions(ids=args.ids, categories=args.category, limit=args.limit)
    results = asyncio.run(run_eval(questions, agent, settings, args.transport, args.concurrency))
    out = args.out or ROOT / "evals" / "runs" / (
        f"{agent.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    run = save_run(out, agent, results, settings, {"transport": args.transport})
    print(report(run))
    print(f"\nsaved {out}")
    acc = run["summary"]["overall"]["accuracy"]
    if args.min_accuracy is not None and (acc is None or acc < args.min_accuracy):
        print(f"FAIL: accuracy {_pct(acc)} is below --min-accuracy {_pct(args.min_accuracy)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
