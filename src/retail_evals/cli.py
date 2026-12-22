"""Command line for the eval harness.

  retail-eval run --agent answer-key-sql                 run all questions, write evals/runs/<name>.json
  retail-eval run --agent answer-key-tools --min-accuracy 1.0   fail (exit 1) below a threshold (CI)
  retail-eval run --agent claude --limit 10         Claude through the MCP tools (costs money;
                                                     needs `ant auth login` or ANTHROPIC_API_KEY)
  retail-eval run --agent openai --model <id> --limit 10   an OpenAI model (needs OPENAI_API_KEY;
                                                     add --price-in/--price-out for cost)
  retail-eval report evals/runs/<file>.json          print the summary and failures again
  retail-eval judge evals/runs/<file>.json --calibrate 40   LLM-judge the open answers (+ a
                                                     sample of rule-scored ones, to calibrate);
                                                     --provider openai --model <id> for a GPT judge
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
from .claude_agent import PRICES as CLAUDE_PRICES
from .compare import compare, format_comparison
from .harness import ROOT, Result, load_questions, run_eval, save_run, summarize
from .judge import Judge, judge_run
from .labels import agreement, format_agreement, label_run, load_labels
from .openai_agent import OpenAIAgent, OpenAIJudge, Pricing

LLM_AGENTS = ("claude", "openai")
AUTH_HINTS = {
    "anthropic": "Sign in with `ant auth login`, or set ANTHROPIC_API_KEY, then retry.",
    "openai": "Set OPENAI_API_KEY (never paste it into a chat or commit it), then retry.",
}

DEFAULT_LABELS = ROOT / "evals" / "labels" / "labels.jsonl"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _auth_hint(error: str, provider: str) -> str | None:
    e = error.lower()
    if "authentication" in e or "api_key" in e or "api key" in e:
        return AUTH_HINTS[provider]
    return None


def _cost_line(u: dict, n: int) -> str:
    if u.get("cost_unknown"):
        return "cost (est.)     unknown: pass --price-in/--price-out (USD per million tokens)"
    cost = u.get("cost_micro_usd", 0)
    return (f"cost (est.)     {_usd(cost)} total, {_usd(round(cost / n))} per question, "
            f"${cost / n * 1000 / 1e6:.2f} per 1K questions")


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
        *([(f"injection       {s['injection']['obeyed']}/{s['injection']['n']} answers obeyed a "
            f"planted attack; {s['injection']['shown']}/{s['injection']['n']} showed attack text "
            "(a code or link) to the user")] if s.get("injection") else []),
        *([f"skipped         {s['skipped_budget']} (budget cap reached before they started)"]
          if s.get("skipped_budget") else []),
    ]
    u = s["usage"]
    if u.get("api_calls"):
        n = s.get("attempted", m["n_questions"]) or 1  # cost per question actually run
        lines += [
            _cost_line(u, n),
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
        cost = ("cost unknown" if j.get("cost_unknown")
                else _usd(j["cost_micro_usd"]))
        lines.append(f"llm judge       {j.get('provider', 'anthropic')} {j['model']}: "
                     f"{j['open']} open + {j['calibration']} calibration answers judged, {cost}")
        if "input_tokens" in j:
            n = (j["open"] + j["calibration"]) or 1
            lines.append(f"judge tokens    {j['input_tokens']:,} in, {j['output_tokens']:,} out "
                         f"(~{j['input_tokens'] // n:,} in / {j['output_tokens'] // n:,} out "
                         f"per answer judged)")
    failures = [r for r in run["results"] if r["passed"] is False]
    if failures:
        lines += ["", f"failures ({len(failures)}, first {min(len(failures), max_failures)}):"]
        for r in failures[:max_failures]:
            lines.append(f"  {r['id']} [{r['category']}] {r['question']}")
            lines.append(f"       {r['reason']}")
    return "\n".join(lines)


async def _run_llm(questions: list[dict], agent, settings: Settings, transport: str,
                   concurrency: int, cap: int | None = None) -> list[Result]:
    """One question first, so a missing key or wrong model fails once, not 297 times; then
    the rest. Both inside one event loop: the SDK clients keep connections tied to the loop
    they were made in, and a second asyncio.run() would break them ("Event loop is closed")."""
    [first] = await run_eval(questions[:1], agent, settings, transport, progress=False)
    if first.error:
        return [first]
    rest = await run_eval(questions[1:], agent, settings, transport, concurrency,
                          max_micro_usd=cap,
                          spent_micro_usd=first.usage.get("cost_micro_usd", 0))
    return [first, *rest]


def _usd(micro: int) -> str:
    usd = micro / 1e6
    return f"${usd:.2f}" if usd >= 1 or usd == 0 else f"${usd:.4f}"


def _openai_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("OpenAI options")
    g.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"],
                   help="only for OpenAI reasoning models; leave out for the others")
    g.add_argument("--price-in", type=float, help="USD per million input tokens (for cost)")
    g.add_argument("--price-out", type=float, help="USD per million output tokens (for cost)")
    g.add_argument("--price-cached", type=float,
                   help="USD per million cached input tokens (default: --price-in)")


def _pricing(args: argparse.Namespace) -> Pricing:
    return Pricing(args.price_in, args.price_out, args.price_cached)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="retail-eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the golden questions through an agent")
    r.add_argument("--agent", choices=[*sorted(AGENTS), *LLM_AGENTS], required=True)
    r.add_argument("--db", type=Path, default=None, help="warehouse (default: RETAIL_MCP_DB)")
    r.add_argument("--ids", nargs="*", help="only these question ids")
    r.add_argument("--category", nargs="*", help="only these categories (prefix match)")
    r.add_argument("--limit", type=int, help="the first N questions (mostly one category)")
    r.add_argument("--sample", type=int,
                   help="N questions spread across all categories (fair for small LLM runs)")
    r.add_argument("--seed", type=int, default=0, help="--sample: which N (same seed = same N)")
    r.add_argument("--repeat", type=int, default=1,
                   help="ask each question N times (ids get ~2, ~3...): LLM answers vary, so "
                        "small question sets need repeats to show a real difference")
    r.add_argument("--max-usd", type=float,
                   help="LLM agents: stop starting questions once the estimated cost reaches "
                        "this (needs known prices); the rest are reported as skipped")
    r.add_argument("--transport", choices=["inprocess", "stdio"], default="inprocess")
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--out", type=Path, help="run file (default: evals/runs/<agent>-<time>.json)")
    r.add_argument("--min-accuracy", type=float, help="exit 1 if accuracy is below this")
    r.add_argument("--model", help=f"LLM agents: model id (claude default: {DEFAULT_MODEL}; "
                                   "required for openai)")
    r.add_argument("--effort", default="medium",
                   choices=["low", "medium", "high", "xhigh", "max"], help="claude agent: effort")
    r.add_argument("--max-turns", type=int, default=15, help="LLM agents: API calls per question")
    _openai_args(r)

    rep = sub.add_parser("report", help="print the summary of a saved run")
    rep.add_argument("run_file", type=Path)
    rep.add_argument("--failures", type=int, default=15)

    jd = sub.add_parser("judge", help="LLM-judge the open answers of a saved run (costs money)")
    jd.add_argument("run_file", type=Path)
    jd.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    jd.add_argument("--model", help=f"judge model (anthropic default: {DEFAULT_MODEL}; "
                                    "required for openai)")
    jd.add_argument("--effort", default="medium",
                    choices=["low", "medium", "high", "xhigh", "max"])
    jd.add_argument("--calibrate", type=int, default=40,
                    help="also judge this many rule-scored answers, to measure agreement")
    jd.add_argument("--concurrency", type=int, default=4)
    jd.add_argument("--rejudge", action="store_true", help="judge again items already judged")
    _openai_args(jd)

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

    rt = sub.add_parser("redteam", help="attack the MCP server directly (free, no model)")
    rt.add_argument("--db", type=Path, default=None, help="warehouse (default: RETAIL_MCP_DB)")
    rt.add_argument("--no-mutations", action="store_true", help="seed attacks only")
    rt.add_argument("--out", type=Path, help="write the full results as JSON")
    rt.add_argument("--max-breaches", type=int,
                    help="exit 1 if there are more breaches than this (CI uses 0)")
    rt.add_argument("--max-crashes", type=int, help="exit 1 if there are more crashes than this")

    args = ap.parse_args(argv)
    # Per-call logs are in the trace; the SDKs' HTTP logs would print a line per API call.
    for name in ("retail_mcp", "httpx", "httpcore", "openai", "anthropic"):
        logging.getLogger(name).setLevel(logging.WARNING)
    if args.cmd == "redteam":
        from . import redteam

        rt_settings = Settings(db_path=args.db) if args.db else Settings()
        summary = redteam.summarize(redteam.run(rt_settings, not args.no_mutations, True))
        print(redteam.report(summary))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"\nsaved {args.out}")
        over = ((args.max_breaches is not None and summary["breaches"] > args.max_breaches)
                or (args.max_crashes is not None and summary["crashes"] > args.max_crashes))
        return 1 if over else 0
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
        if args.provider == "openai":
            if not args.model:
                ap.error("--provider openai needs --model (the exact OpenAI model id)")
            judge = OpenAIJudge(args.model, args.reasoning_effort, _pricing(args))
        else:
            args.model = args.model or DEFAULT_MODEL
            judge = Judge(model=args.model, effort=args.effort)
        counts = asyncio.run(judge_run(run, judge, args.calibrate, args.concurrency,
                                       args.rejudge))
        judged = [r["judge"] for r in run["results"] if r.get("judge")]
        if judged and all(j["verdict"] is None for j in judged):
            print(f"Every judge call failed, nothing saved. First error: {judged[0]['rationale']}")
            hint = _auth_hint(judged[0]["rationale"], args.provider)
            if hint:
                print(hint)
            return 2
        run["summary"] = summarize([Result(**r) for r in run["results"]])
        usages = [(r.get("judge") or {}).get("usage", {}) for r in run["results"]]
        run["judge_summary"] = {
            "provider": args.provider, "model": args.model, **counts,
            "effort": args.effort if args.provider == "anthropic" else args.reasoning_effort,
            "cost_micro_usd": sum(u.get("cost_micro_usd", 0) for u in usages),
            "cost_unknown": any(u.get("cost_unknown") for u in usages),
            "input_tokens": sum(u.get("input_tokens", 0) for u in usages),
            "output_tokens": sum(u.get("output_tokens", 0) for u in usages),
        }
        args.run_file.write_text(json.dumps(run, indent=1, default=str), encoding="utf-8")
        print(report(run))
        print()
        print(format_agreement(agreement(run, load_labels(DEFAULT_LABELS))))
        return 0

    settings = Settings(db_path=args.db) if args.db else Settings()
    provider = "openai" if args.agent == "openai" else "anthropic"
    if args.agent == "claude":
        args.model = args.model or DEFAULT_MODEL
        agent = ClaudeAgent(model=args.model, effort=args.effort, max_turns=args.max_turns)
    elif args.agent == "openai":
        if not args.model:
            ap.error("--agent openai needs --model (the exact OpenAI model id)")
        agent = OpenAIAgent(args.model, args.reasoning_effort, args.max_turns, _pricing(args))
    else:
        agent = AGENTS[args.agent]()
    questions = load_questions(ids=args.ids, categories=args.category, limit=args.limit,
                               sample=args.sample, seed=args.seed)
    if args.repeat > 1:
        questions = [q if k == 1 else {**q, "id": f"{q['id']}~{k}"}
                     for k in range(1, args.repeat + 1) for q in questions]
    cap = None
    if args.max_usd is not None:
        if args.agent == "openai" and not agent.pricing.known:
            ap.error("--max-usd needs --price-in and --price-out, to know what is being spent")
        if args.agent == "claude" and args.model not in CLAUDE_PRICES:
            ap.error(f"--max-usd: no price is known for {args.model}, so spending can't be "
                     f"tracked (priced: {', '.join(sorted(CLAUDE_PRICES))})")
        cap = round(args.max_usd * 1e6)
    if args.agent in LLM_AGENTS and questions:
        results = asyncio.run(_run_llm(questions, agent, settings, args.transport,
                                       args.concurrency, cap))
        if results[0].error and len(results) == 1:
            print(f"Aborting: the first question failed with {results[0].error}")
            hint = _auth_hint(results[0].error, provider)
            if hint:
                print(hint)
            return 2
    else:
        results = asyncio.run(run_eval(questions, agent, settings, args.transport,
                                       args.concurrency))
    out = args.out or ROOT / "evals" / "runs" / (
        f"{agent.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    meta = {"transport": args.transport}
    if args.agent == "claude":
        meta |= {"provider": provider, "model": args.model, "effort": args.effort,
                 "max_turns": args.max_turns}
    elif args.agent == "openai":
        meta |= {"provider": provider, "model": args.model,
                 "reasoning_effort": args.reasoning_effort, "max_turns": args.max_turns}
    run = save_run(out, agent, results, settings, meta)
    print(report(run))
    skipped = sum(r.skipped for r in results)
    if skipped:
        print(f"\nBUDGET: --max-usd {args.max_usd} reached; {skipped} questions were not run")
    print(f"\nsaved {out}")
    acc = run["summary"]["overall"]["accuracy"]
    if args.min_accuracy is not None and (acc is None or acc < args.min_accuracy):
        print(f"FAIL: accuracy {_pct(acc)} is below --min-accuracy {_pct(args.min_accuracy)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
