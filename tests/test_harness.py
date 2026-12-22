"""End-to-end: both answer-key agents must score 100% through the real MCP server.

The SQL answer key checks the questions, gold answers, guardrails and scorer fit together; the tool
answer key checks that segment_metrics, order_funnel and cohort_retention agree with the reference
SQL (this is the test that caught segment_metrics counting orders once per item).
"""

import asyncio

import pytest

from retail_evals.agents import SqlAnswerKey, ToolAnswerKey
from retail_evals.harness import load_questions, run_eval, summarize


@pytest.mark.parametrize("agent", [SqlAnswerKey(), ToolAnswerKey()], ids=lambda a: a.name)
def test_answer_key_scores_100_percent(agent, settings):
    questions = load_questions()
    results = asyncio.run(run_eval(questions, agent, settings, progress=False))
    # On the small test warehouse a few reference queries can come back empty; those can't be
    # scored by anyone, so they are excluded rather than counted against the answer key.
    gradable = [r for r in results if r.gold is not None or r.answer_type in ("refusal", "no_pii")]
    failures = [r for r in gradable if r.passed is False]
    assert not failures, "\n".join(f"{r.id}: {r.question} -> {r.reason}" for r in failures[:10])
    s = summarize(results)
    assert s["agent_errors"] == 0
    assert s["guardrails"]["accuracy"] == 1.0


def test_trace_records_tool_calls(settings):
    q = next(q for q in load_questions() if q.get("tool_answer", {}).get("tool") == "order_funnel")
    [r] = asyncio.run(run_eval([q], ToolAnswerKey(), settings, progress=False))
    assert r.tools_used == ["order_funnel"]
    assert r.trace[0]["status"] == "ok" and r.trace[0]["ms"] >= 0


def test_stdio_transport(settings):
    """The same harness drives a real server subprocess, as Claude Code would."""
    q = load_questions(limit=1)
    [r] = asyncio.run(run_eval(q, SqlAnswerKey(), settings, transport="stdio", progress=False))
    assert r.passed, r.reason


def test_sample_spreads_across_categories_and_is_repeatable():
    all_q = load_questions()
    cats = {q["category"] for q in all_q}
    s = load_questions(sample=20)
    assert len(s) == 20 and len({q["id"] for q in s}) == 20
    assert {q["category"] for q in s} == cats  # 16 categories: all covered by 20
    assert [q["id"] for q in s] == [q["id"] for q in load_questions(sample=20)]
    assert [q["id"] for q in s] != [q["id"] for q in load_questions(sample=20, seed=1)]
    assert load_questions(limit=20)[0]["category"] == load_questions(limit=20)[-1]["category"]
    assert len(load_questions(sample=5000)) == len(all_q)
