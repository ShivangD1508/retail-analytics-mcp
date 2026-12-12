"""Human labels and agreement between graders (judge, rules, human).

Labelling is blind: the labeller sees the question, the reference data, the agent's tool calls
and its answer, but not the judge's or the scorer's verdict, so the label is independent.
Labels are saved one per line as they are given (quit any time and resume later), keyed by
question id plus a hash of the answer, so a label never carries over to a different answer.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .stats import cohen_kappa, interpret_kappa, kappa_ci


def answer_sha(result: dict[str, Any]) -> str:
    blob = json.dumps(result.get("answer"), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_labels(path: Path) -> dict[tuple[str, str], str]:
    if not path.exists():
        return {}
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            labels[(rec["id"], rec["answer_sha"])] = rec["label"]
    return labels


def items_to_label(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Everything the judge graded; before any judging, the open questions."""
    judged = [r for r in run["results"] if (r.get("judge") or {}).get("verdict")]
    return judged or [r for r in run["results"]
                      if r["answer_type"] == "open" and r.get("answer") is not None]


def _show(r: dict[str, Any], i: int, n: int) -> str:
    a = r.get("answer") or {}
    calls = "\n".join(f"    {c['tool']}({json.dumps(c['args'], default=str)[:200]}) -> "
                      f"{c['status']}: {c.get('output', '')[:300]}"
                      for c in r.get("trace", [])[:6]) or "    (none)"
    gold = json.dumps(r.get("gold"), default=str)[:800] if r.get("gold") is not None else "(none)"
    return (f"\n{'=' * 78}\n[{i}/{n}] {r['id']}  {r['question']}\n\n"
            f"reference data:\n    {gold}\n\nagent's tool calls:\n{calls}\n\n"
            f"agent's answer:\n    value:   {json.dumps(a.get('value'), default=str)}\n"
            f"    refused: {a.get('refused')}\n    text:    {a.get('text', '')}\n")


def label_run(run: dict[str, Any], path: Path, labeler: str = "me",
              input_fn: Callable[[str], str] = input, print_fn: Callable[[str], Any] = print
              ) -> int:
    """Interactive, blind labelling. Returns how many new labels were saved."""
    existing = load_labels(path)
    todo = [r for r in items_to_label(run) if (r["id"], answer_sha(r)) not in existing]
    print_fn(f"{len(todo)} answers to label ({len(existing)} already in {path}). "
             "Is each answer correct and supported by the data?")
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = 0
    for i, r in enumerate(todo, 1):
        print_fn(_show(r, i, len(todo)))
        while (choice := input_fn("[p]ass  [f]ail  [s]kip  [q]uit > ").strip().lower()[:1]) \
                not in ("p", "f", "s", "q"):
            pass
        if choice == "q":
            break
        if choice == "s":
            continue
        note = input_fn("note (optional) > ").strip()
        rec = {"id": r["id"], "answer_sha": answer_sha(r),
               "label": "pass" if choice == "p" else "fail", "labeler": labeler, "note": note}
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        saved += 1
    return saved


def _verdict(passed: bool | None) -> str | None:
    return None if passed is None else ("pass" if passed else "fail")


def _compare(name: str, pairs: list[tuple[str, str, str]]) -> dict[str, Any]:
    """pairs: (id, rater_a, rater_b)."""
    a, b = [p[1] for p in pairs], [p[2] for p in pairs]
    k = cohen_kappa(a, b)
    lo, hi = kappa_ci(a, b) if pairs else (None, None)
    return {"name": name, **k, "kappa_ci95": [lo, hi], "reading": interpret_kappa(k["kappa"]),
            "disagreements": [p[0] for p in pairs if p[1] != p[2]]}


def agreement(run: dict[str, Any], labels: dict[tuple[str, str], str] | None = None
              ) -> list[dict[str, Any]]:
    """Agreement between each pair of graders, over the items both graded."""
    labels = labels or {}
    jr, jh, rh = [], [], []
    for r in run["results"]:
        judge = (r.get("judge") or {}).get("verdict")
        rule = _verdict(r["passed"]) if r["answer_type"] != "open" else None
        human = labels.get((r["id"], answer_sha(r)))
        if judge and rule:
            jr.append((r["id"], judge, rule))
        if judge and human:
            jh.append((r["id"], judge, human))
        if rule and human:
            rh.append((r["id"], rule, human))
    out = [_compare("judge vs rule scorer (calibration)", jr)]
    if labels:
        out += [_compare("judge vs human", jh), _compare("rule scorer vs human", rh)]
    return out


def format_agreement(rows: list[dict[str, Any]]) -> str:
    lines = ["# Grader agreement (Cohen's kappa)", ""]
    for row in rows:
        if not row["n"]:
            lines.append(f"{row['name']}: no items graded by both")
            continue
        k = row["kappa"]
        ci = row["kappa_ci95"]
        lines.append(f"{row['name']}  (n={row['n']})")
        lines.append(f"  kappa      {k if k is not None else 'n/a'}  -> {row['reading']}"
                     + (f"   95% CI [{ci[0]}, {ci[1]}]" if ci[0] is not None else ""))
        lines.append(f"  agreement  {row['agreement']:.1%}")
        lines.append(f"  counts     {row['confusion']}   (first rater/second rater)")
        if row["disagreements"]:
            lines.append(f"  disagree   {', '.join(row['disagreements'][:20])}")
        lines.append("")
    return "\n".join(lines)
