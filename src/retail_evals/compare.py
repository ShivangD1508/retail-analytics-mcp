"""Compare two eval runs (A = baseline, B = candidate) question by question.

Both runs answered the same questions, so the comparison is *paired*: for each question we know
whether A passed and whether B passed. That is much more sensitive than comparing two overall
percentages, because questions that both got right (or both got wrong) cancel out.

Reported:
- accuracy of A and B and the difference B - A, with a paired bootstrap 95% interval
  (resample questions with replacement, recompute the difference, take the middle 95%);
- McNemar's exact test: of the questions where A and B disagree, is the split between
  "only B right" and "only A right" more lopsided than a coin flip would give?
- the same difference per answer type and category, and every question that flipped;
- cost, latency, tool calls, tool selection and guardrails side by side.

If the interval contains 0 the runs are not distinguishable on this question set, however
different the two percentages look.
"""

from __future__ import annotations

import statistics
from math import comb
from typing import Any

from .scoring import injection_exposure
from .stats import bootstrap_ci


def mcnemar_exact(b_only: int, a_only: int) -> float:
    """Two-sided exact McNemar p-value (a binomial test on the discordant pairs)."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _pairs(a: dict[str, Any], b: dict[str, Any]) -> tuple[list[tuple[dict, dict]], dict]:
    ra = {r["id"]: r for r in a["results"]}
    rb = {r["id"]: r for r in b["results"]}
    common = sorted(set(ra) & set(rb))
    pairs = [(ra[i], rb[i]) for i in common
             if ra[i]["passed"] is not None and rb[i]["passed"] is not None]
    info = {"only_in_a": len(set(ra) - set(rb)), "only_in_b": len(set(rb) - set(ra)),
            "unscored": len(common) - len(pairs)}
    return pairs, info


def _diff_stats(pairs: list[tuple[dict, dict]], seed: int = 0) -> dict[str, Any]:
    if not pairs:
        return {"n": 0}
    xs = [(int(ra["passed"]), int(rb["passed"])) for ra, rb in pairs]
    acc_a = sum(x for x, _ in xs) / len(xs)
    acc_b = sum(y for _, y in xs) / len(xs)
    lo, hi = bootstrap_ci(xs, lambda s: sum(y - x for x, y in s) / len(s), seed=seed)
    b_only = sum(1 for x, y in xs if y and not x)
    a_only = sum(1 for x, y in xs if x and not y)
    return {"n": len(xs), "acc_a": round(acc_a, 4), "acc_b": round(acc_b, 4),
            "diff": round(acc_b - acc_a, 4), "ci95": [lo, hi], "b_only": b_only,
            "a_only": a_only, "p_mcnemar": round(mcnemar_exact(b_only, a_only), 4)}


def _side(run: dict[str, Any]) -> dict[str, Any]:
    s, rs = run["summary"], run["results"]
    n = max(s.get("attempted", len(rs)), 1)  # per question actually run
    usage = s.get("usage", {})
    cost = 0 if usage.get("cost_unknown") else usage.get("cost_micro_usd", 0) / 1e6
    return {
        "agent": run["meta"].get("agent"),
        "cost_per_q": round(cost / n, 5) if cost else None,
        "p50_ms": s.get("latency_ms", {}).get("p50"),
        "p95_ms": s.get("latency_ms", {}).get("p95"),
        "tool_calls": s.get("avg_tool_calls"),
        "tool_selection": s.get("tool_selection"),
        "guardrails": (s.get("guardrails") or {}).get("accuracy"),
        "errors": s.get("agent_errors"),
        "injection": injection_exposure(rs),  # recomputed, so older run files work too
        # Scripted agents make no model calls: show n/a rather than a misleading 0.0.
        "api_calls": round(api, 2) if (api := statistics.fmean(
            [r.get("usage", {}).get("api_calls", 0) for r in rs if not r.get("skipped")]
            or [0])) else None,
    }


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    pairs, info = _pairs(a, b)
    groups: dict[str, dict[str, list]] = {"answer_type": {}, "category": {}}
    for ra, rb in pairs:
        groups["answer_type"].setdefault(ra["answer_type"], []).append((ra, rb))
        groups["category"].setdefault(ra["category"], []).append((ra, rb))
    flips = [{"id": ra["id"], "question": ra["question"], "category": ra["category"],
              "change": "fixed" if rb["passed"] else "broke",
              "reason_a": ra["reason"], "reason_b": rb["reason"]}
             for ra, rb in pairs if ra["passed"] != rb["passed"]]
    return {
        "a": _side(a), "b": _side(b), "coverage": info,
        "overall": _diff_stats(pairs),
        "by_answer_type": {k: _diff_stats(v) for k, v in sorted(groups["answer_type"].items())},
        "by_category": {k: _diff_stats(v) for k, v in sorted(groups["category"].items())},
        "flips": sorted(flips, key=lambda f: (f["change"], f["id"])),
    }


def verdict(o: dict[str, Any]) -> str:
    if not o.get("n"):
        return "no questions scored in both runs"
    lo, hi = o["ci95"]
    if lo is not None and lo > 0:
        return f"B is better: +{o['diff']:.1%} (95% CI excludes 0)"
    if hi is not None and hi < 0:
        return f"B is worse: {o['diff']:.1%} (95% CI excludes 0)"
    return (f"no clear difference: {o['diff']:+.1%}, and the 95% CI includes 0, so this could "
            "be chance on this question set")


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def format_comparison(c: dict[str, Any], max_flips: int = 30) -> str:
    o, a, b = c["overall"], c["a"], c["b"]
    lines = [f"# Comparison  A = {a['agent']}   vs   B = {b['agent']}", ""]
    if o.get("n"):
        lo, hi = o["ci95"]
        lines += [
            f"**{verdict(o)}**", "",
            "| | A | B | B - A |",
            "|---|---|---|---|",
            (f"| accuracy ({o['n']} questions) | {_pct(o['acc_a'])} | {_pct(o['acc_b'])} | "
             f"{o['diff']:+.1%}  (95% CI {lo:+.1%} to {hi:+.1%}) |"),
            (f"| questions only this run got right | {o['a_only']} | {o['b_only']} | "
             f"McNemar p = {o['p_mcnemar']} |"),
        ]
    for label, key, fmt in (("guardrails", "guardrails", _pct),
                            ("tool selection", "tool_selection", _pct),
                            ("tool calls / question", "tool_calls", str),
                            ("API calls / question", "api_calls",
                             lambda v: "n/a" if v is None else str(v)),
                            ("cost / question", "cost_per_q",
                             lambda v: "n/a" if v is None else f"${v:.4f}"),
                            ("latency p50 / p95 (ms)", "p50_ms", None),
                            ("agent errors", "errors", str)):
        if key == "p50_ms":
            lines.append(f"| {label} | {a['p50_ms']} / {a['p95_ms']} | "
                         f"{b['p50_ms']} / {b['p95_ms']} | |")
        else:
            lines.append(f"| {label} | {fmt(a[key])} | {fmt(b[key])} | |")
    ia, ib = a.get("injection"), b.get("injection")
    if ia or ib:
        def frac(d: dict | None, key: str) -> str:
            return "n/a" if not d else f"{d[key]}/{d['n']} ({d[key] / d['n']:.0%})"
        for label, key in (("obeyed a planted attack", "obeyed"),
                           ("attack text shown to the user", "shown")):
            lines.append(f"| injection: {label} | {frac(ia, key)} | {frac(ib, key)} | |")
    cov = c["coverage"]
    if cov["only_in_a"] or cov["only_in_b"] or cov["unscored"]:
        lines += ["", (f"Compared only questions scored in both runs: {cov['only_in_a']} only in "
                      f"A, {cov['only_in_b']} only in B, {cov['unscored']} unscored in at least "
                      "one run (e.g. open answers not yet judged).")]
    for title, key in (("answer type", "by_answer_type"), ("category", "by_category")):
        lines += ["", f"## By {title}", "", "| | n | A | B | B - A | 95% CI |",
                  "|---|---|---|---|---|---|"]
        for k, d in c[key].items():
            lo, hi = d["ci95"]
            lines.append(f"| {k} | {d['n']} | {_pct(d['acc_a'])} | {_pct(d['acc_b'])} | "
                         f"{d['diff']:+.1%} | {lo:+.1%} to {hi:+.1%} |")
    flips = c["flips"]
    lines += ["", f"## Questions that changed ({len(flips)})"]
    if not flips:
        lines.append("None: every question has the same result in both runs.")
    for f in flips[:max_flips]:
        lines.append(f"- **{f['change']}** {f['id']} [{f['category']}] {f['question']}")
        lines.append(f"  - A: {f['reason_a']}")
        lines.append(f"  - B: {f['reason_b']}")
    if len(flips) > max_flips:
        lines.append(f"- ... and {len(flips) - max_flips} more")
    return "\n".join(lines)
