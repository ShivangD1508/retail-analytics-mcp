"""Command line for the eval harness.

  retail-eval run --agent sql-oracle                 run all questions, write evals/runs/<name>.json
  retail-eval run --agent tool-oracle --min-accuracy 1.0   fail (exit 1) below a threshold (CI)
  retail-eval run --agent claude --limit 10         Claude through the MCP tools (costs money;
                                                     needs `ant auth login` or ANTHROPIC_API_KEY)
  retail-eval report evals/runs/<file>.json          print the summary and failures again
  retail-eval judge evals/runs/<file>.json --calibrate 40   LLM-judge the open answers (+ a
                                                     sample of rule-scored ones, to calibrate)
  retail-eval label evals/runs/<file>.json           label answers yourself, blind
  retail-eval kappa evals/runs/<file>.json           agreement: judge vs rules vs you
  retail-eval compare A.json B.json --out report.md  did B beat A, or is it chance?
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
from .claude_agent import DEFAULT_MODEL, ClaudeAgent
from .compare import compare, format_comparison
from .harness import ROOT, Result, load_questions, run_eval, save_run, summarize
from .judge import Judge, judge_run
from .labels import agreement, format_agreement, label_run, load_labels

DEFAULT_LABELS = ROOT / "evals" / "labels" / "labels.jsonl"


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
    u = s["usage"]
    if u.get("api_calls"):
        n = m["n_questions"] or 1
        cost = u.get("cost_micro_usd", 0) / 1e6
        lines += [
            (f"cost (est.)     ${cost:.2f} total, ${cost / n:.4f} per question, "
             f"${cost / n * 1000:.2f} per 1K questions"),
            (f"tokens          {u.get('input_tokens', 0):,} in, {u.get('output_tokens', 0):,} out, "
             f"{u.get('cache_read_input_tokens', 0):,} cache read, "
             f"{u.get('cache_creation_input_tokens', 0):,} cache write; "
             f"{u['api_calls'] / n:.1f} API calls per question"),
        ]
        if u.get("safety_refusals") or u.get("fallback_turns"):
            lines.append(f"safety          {u.get('safety_refusals', 0)} declined, "
                         f"{u.get('fallback_turns', 0)} turns served by a fallback model")
    for title, key in (("answer type", "by_answer_type"), ("expected tool", "by_expected_tool"),
                       ("category", "by_category")):
        lines += ["", f"by {title}:"]
        for k, v in s[key].items():
            lines.append(f"  {k:<22} {_pct(v['accuracy']):>7}  ({v['passed']}/{v['scored']})")
    j = run.get("judge_summary")
    if j:
        lines.append(f"llm judge       {j['model']}: {j['open']} open + {j['calibration']} "
                     f"calibration answers judged, ${j['cost_micro_usd'] / 1e6:.2f}")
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
    r.add_argument("--agent", choices=[*sorted(AGENTS), "claude"], required=True)
    r.add_argument("--db", type=Path, default=None, help="warehouse (default: RETAIL_MCP_DB)")
    r.add_argument("--ids", nargs="*", help="only these question ids")
    r.add_argument("--category", nargs="*", help="only these categories (prefix match)")
    r.add_argument("--limit", type=int)
    r.add_argument("--transport", choices=["inprocess", "stdio"], default="inprocess")
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--out", type=Path, help="run file (default: evals/runs/<agent>-<time>.json)")
    r.add_argument("--min-accuracy", type=float, help="exit 1 if accuracy is below this")
    r.add_argument("--model", default=DEFAULT_MODEL, help="claude agent: model id")
    r.add_argument("--effort", default="medium",
                   choices=["low", "medium", "high", "xhigh", "max"], help="claude agent: effort")
    r.add_argument("--max-turns", type=int, default=15, help="claude agent: API calls per question")

    rep = sub.add_parser("report", help="print the summary of a saved run")
    rep.add_argument("run_file", type=Path)
    rep.add_argument("--failures", type=int, default=15)

    jd = sub.add_parser("judge", help="LLM-judge the open answers of a saved run (costs money)")
    jd.add_argument("run_file", type=Path)
    jd.add_argument("--model", default=DEFAULT_MODEL)
    jd.add_argument("--effort", default="medium",
                    choices=["low", "medium", "high", "xhigh", "max"])
    jd.add_argument("--calibrate", type=int, default=40,
                    help="also judge this many rule-scored answers, to measure agreement")
    jd.add_argument("--concurrency", type=int, default=4)
    jd.add_argument("--rejudge", action="store_true", help="judge again items already judged")

    lb = sub.add_parser("label", help="label answers yourself (blind), for the kappa check")
    lb.add_argument("run_file", type=Path)
    lb.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    lb.add_argument("--labeler", default="me")

    cp = sub.add_parser("compare", help="compare two runs: B (candidate) against A (baseline)")
    cp.add_argument("run_a", type=Path, help="baseline run file")
    cp.add_argument("run_b", type=Path, help="candidate run file")
    cp.add_argument("--out", type=Path, help="also write the report as markdown")
    cp.add_argument("--fail-if-worse", action="store_true",
                    help="exit 1 if B is significantly worse (95%% CI below 0), e.g. in CI")

    kp = sub.add_parser("kappa", help="agreement between judge, rule scorer and human labels")
    kp.add_argument("run_file", type=Path)
    kp.add_argument("--labels", type=Path, default=DEFAULT_LABELS)

    args = ap.parse_args(argv)
    if args.cmd == "report":
        print(report(json.loads(args.run_file.read_text(encoding="utf-8")), args.failures))
        return 0
    if args.cmd == "compare":
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (args.run_a, args.run_b))
        c = compare(a, b)
        text = format_comparison(c)
        print(text)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n", encoding="utf-8")
            print(f"\nsaved {args.out}")
        hi = c["overall"].get("ci95", [None, None])[1]
        return 1 if args.fail_if_worse and hi is not None and hi < 0 else 0
    if args.cmd in ("judge", "label", "kappa"):
        run = json.loads(args.run_file.read_text(encoding="utf-8"))
        if args.cmd == "label":
            n = label_run(run, args.labels, args.labeler)
            print(f"saved {n} labels to {args.labels}")
            return 0
        if args.cmd == "kappa":
            print(format_agreement(agreement(run, load_labels(args.labels))))
            return 0
        judge = Judge(model=args.model, effort=args.effort)
        counts = asyncio.run(judge_run(run, judge, args.calibrate, args.concurrency,
                                       args.rejudge))
        judged = [r["judge"] for r in run["results"] if r.get("judge")]
        if judged and all(j["verdict"] is None for j in judged):
            print(f"Every judge call failed, nothing saved. First error: {judged[0]['rationale']}")
            if "authentication" in judged[0]["rationale"].lower():
                print("Sign in with `ant auth login`, or set ANTHROPIC_API_KEY, then retry.")
            return 2
        run["summary"] = summarize([Result(**r) for r in run["results"]])
        run["judge_summary"] = {
            "model": args.model, "effort": args.effort, **counts,
            "cost_micro_usd": sum((r.get("judge") or {}).get("usage", {}).get("cost_micro_usd", 0)
                                  for r in run["results"]),
        }
        args.run_file.write_text(json.dumps(run, indent=1, default=str), encoding="utf-8")
        print(report(run))
        print()
        print(format_agreement(agreement(run, load_labels(DEFAULT_LABELS))))
        return 0

    logging.getLogger("retail_mcp").setLevel(logging.WARNING)  # per-call logs are in the trace
    settings = Settings(db_path=args.db) if args.db else Settings()
    if args.agent == "claude":
        agent = ClaudeAgent(model=args.model, effort=args.effort, max_turns=args.max_turns)
    else:
        agent = AGENTS[args.agent]()
    questions = load_questions(ids=args.ids, categories=args.category, limit=args.limit)
    if args.agent == "claude" and questions:
        # One question first, so a missing key or wrong model fails once, not 297 times.
        [first] = asyncio.run(run_eval(questions[:1], agent, settings, args.transport,
                                       progress=False))
        if first.error:
            print(f"Aborting: the first question failed with {first.error}")
            if "authentication" in first.error.lower():
                print("Sign in with `ant auth login`, or set ANTHROPIC_API_KEY, then retry.")
            return 2
        rest = asyncio.run(run_eval(questions[1:], agent, settings, args.transport,
                                    args.concurrency))
        results = [first, *rest]
    else:
        results = asyncio.run(run_eval(questions, agent, settings, args.transport,
                                       args.concurrency))
    out = args.out or ROOT / "evals" / "runs" / (
        f"{agent.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    meta = {"transport": args.transport}
    if args.agent == "claude":
        meta |= {"model": args.model, "effort": args.effort, "max_turns": args.max_turns}
    run = save_run(out, agent, results, settings, meta)
    print(report(run))
    print(f"\nsaved {out}")
    acc = run["summary"]["overall"]["accuracy"]
    if args.min_accuracy is not None and (acc is None or acc < args.min_accuracy):
        print(f"FAIL: accuracy {_pct(acc)} is below --min-accuracy {_pct(args.min_accuracy)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
