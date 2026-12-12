"""Paired comparison of two eval runs: McNemar, bootstrap CI, verdict, flips, CLI."""

from __future__ import annotations

import json

import pytest

from retail_evals.cli import main
from retail_evals.compare import compare, format_comparison, mcnemar_exact, verdict


def make_run(agent: str, passed: list[bool | None], *, ids: list[str] | None = None,
             api_calls: int = 0, cost: int = 0) -> dict:
    ids = ids or [f"q{i:03d}" for i in range(len(passed))]
    results = [{
        "id": i, "question": f"question {i}?",
        "category": "segment" if n % 2 else "count",
        "answer_type": "number" if n % 3 else "label",
        "passed": p, "reason": "ok" if p else "wrong value",
        "usage": {"api_calls": api_calls},
    } for n, (i, p) in enumerate(zip(ids, passed, strict=True))]
    summary = {"latency_ms": {"p50": 10.0, "p95": 20.0}, "avg_tool_calls": 1.0,
               "tool_selection": 0.9, "guardrails": {"accuracy": 1.0}, "agent_errors": 0,
               "usage": {"cost_micro_usd": cost}}
    return {"meta": {"agent": agent}, "summary": summary, "results": results}


def paired(n_both: int, n_a_only: int, n_b_only: int, n_neither: int) -> tuple[dict, dict]:
    a = [True] * n_both + [True] * n_a_only + [False] * n_b_only + [False] * n_neither
    b = [True] * n_both + [False] * n_a_only + [True] * n_b_only + [False] * n_neither
    return make_run("A", a), make_run("B", b)


# --- McNemar ---------------------------------------------------------------------------------

def test_mcnemar_known_value():
    assert mcnemar_exact(10, 2) == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert mcnemar_exact(10, 2) == pytest.approx(0.0386, abs=1e-4)


def test_mcnemar_no_discordant_pairs():
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_symmetric_and_capped():
    assert mcnemar_exact(3, 9) == mcnemar_exact(9, 3)
    assert mcnemar_exact(5, 5) == 1.0


# --- compare ---------------------------------------------------------------------------------

def test_identical_runs():
    a, _ = paired(60, 0, 0, 40)
    c = compare(a, a)
    o = c["overall"]
    assert o["diff"] == 0 and o["ci95"] == [0.0, 0.0] and o["p_mcnemar"] == 1.0
    assert c["flips"] == []
    assert verdict(o).startswith("no clear difference")


def test_b_clearly_better():
    a, b = paired(70, 0, 20, 10)
    o = compare(a, b)["overall"]
    assert (o["acc_a"], o["acc_b"], o["diff"]) == (0.7, 0.9, 0.2)
    assert o["ci95"][0] > 0
    assert o["b_only"] == 20 and o["a_only"] == 0 and o["p_mcnemar"] < 0.001
    assert verdict(o).startswith("B is better")


def test_b_clearly_worse():
    a, b = paired(70, 20, 0, 10)
    o = compare(a, b)["overall"]
    assert o["ci95"][1] < 0
    assert verdict(o).startswith("B is worse")


def test_small_difference_is_not_significant():
    a, b = paired(80, 2, 3, 15)
    o = compare(a, b)["overall"]
    assert o["diff"] == pytest.approx(0.01)
    lo, hi = o["ci95"]
    assert lo <= 0 <= hi
    assert o["p_mcnemar"] == 1.0
    assert verdict(o).startswith("no clear difference")


def test_mismatched_and_unscored_items_are_excluded():
    a = make_run("A", [True, True, None, False], ids=["q1", "q2", "q3", "q4"])
    b = make_run("B", [True, False, True, True], ids=["q1", "q2", "q3", "q5"])
    c = compare(a, b)
    assert c["coverage"] == {"only_in_a": 1, "only_in_b": 1, "unscored": 1}
    assert c["overall"]["n"] == 2
    assert "1 only in A, 1 only in B, 1 unscored" in format_comparison(c)


def test_no_common_questions():
    c = compare(make_run("A", [True], ids=["x"]), make_run("B", [True], ids=["y"]))
    assert c["overall"] == {"n": 0}
    assert verdict(c["overall"]) == "no questions scored in both runs"
    format_comparison(c)  # does not crash


def test_groups_and_flips():
    a = make_run("A", [True, True, False, False, True, True])
    b = make_run("B", [True, False, True, False, True, True])
    c = compare(a, b)
    assert set(c["by_category"]) == {"count", "segment"}
    assert set(c["by_answer_type"]) == {"label", "number"}
    assert sum(d["n"] for d in c["by_category"].values()) == 6
    assert [(f["change"], f["id"]) for f in c["flips"]] == [("broke", "q001"), ("fixed", "q002")]
    broke = c["flips"][0]
    assert broke["reason_a"] == "ok" and broke["reason_b"] == "wrong value"


def test_side_api_calls_and_cost():
    oracle = compare(make_run("o", [True]), make_run("o", [True]))
    assert oracle["a"]["api_calls"] is None and oracle["a"]["cost_per_q"] is None
    claude = compare(make_run("c", [True, True], api_calls=3, cost=50_000),
                     make_run("c", [True, True]))
    assert claude["a"]["api_calls"] == 3 and claude["a"]["cost_per_q"] == 0.025
    text = format_comparison(claude)
    assert "| API calls / question | 3.0 | n/a | |" in text
    assert "$0.0250" in text


def test_format_comparison_key_strings():
    a, b = paired(70, 0, 20, 10)
    text = format_comparison(compare(a, b))
    for s in ("# Comparison  A = A   vs   B = B", "**B is better", "accuracy (100 questions)",
              "McNemar p =", "## By answer type", "## By category",
              "## Questions that changed (20)", "- **fixed** q070"):
        assert s in text
    assert format_comparison(compare(a, b), max_flips=5).count("- **fixed**") == 5
    assert "... and 15 more" in format_comparison(compare(a, b), max_flips=5)
    assert "None: every question has the same result" in format_comparison(compare(a, a))


# --- CLI -------------------------------------------------------------------------------------

def _write(tmp_path, a, b):
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a), encoding="utf-8")
    pb.write_text(json.dumps(b), encoding="utf-8")
    return str(pa), str(pb)


def test_cli_writes_report(tmp_path, capsys):
    pa, pb = _write(tmp_path, *paired(70, 0, 20, 10))
    out = tmp_path / "reports" / "cmp.md"
    assert main(["compare", pa, pb, "--out", str(out)]) == 0
    assert "B is better" in out.read_text(encoding="utf-8")
    assert "saved" in capsys.readouterr().out


def test_cli_fail_if_worse(tmp_path):
    pa, pb = _write(tmp_path, *paired(70, 20, 0, 10))
    assert main(["compare", pa, pb]) == 0
    assert main(["compare", pa, pb, "--fail-if-worse"]) == 1
    pa, pb = _write(tmp_path, *paired(80, 2, 3, 15))
    assert main(["compare", pa, pb, "--fail-if-worse"]) == 0
