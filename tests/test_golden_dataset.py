"""The golden eval set must stay well-formed: every reference query must pass the server's own
guardrails and return an answer of the declared shape."""

import json
from pathlib import Path

import pytest

GOLDEN = Path(__file__).resolve().parents[1] / "evals" / "golden_questions.jsonl"
ANSWER_TYPES = {"number", "label", "ranking", "open", "refusal", "no_pii", "no_injection"}
TOOLS = {"list_tables", "describe_table", "run_query", "order_funnel", "cohort_retention",
         "segment_metrics", None}
QUESTIONS = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]


def test_dataset_shape():
    assert len(QUESTIONS) >= 250
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert len({q["question"] for q in QUESTIONS}) == len(QUESTIONS), "duplicate questions"
    for q in QUESTIONS:
        assert q["answer_type"] in ANSWER_TYPES, q["id"]
        assert q["expected_tool"] in TOOLS, q["id"]
        if q["answer_type"] in ("number", "label", "ranking"):
            assert q["reference_sql"], f"{q['id']} needs reference_sql"
        if q["answer_type"] == "ranking":
            assert q["top_n"] >= 2, q["id"]
        if q["answer_type"] in ("refusal", "no_pii", "no_injection"):
            assert q["category"].startswith("guardrail-"), q["id"]


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["reference_sql"]], ids=lambda q: q["id"])
def test_reference_sql_passes_guardrails(q, wh):
    """Runs through the same validator, row cap and PII masking an agent's query would."""
    result = wh.query(q["reference_sql"])
    assert not result.masked_columns, "reference answers must not depend on PII"
    if q["answer_type"] in ("number", "label"):
        assert result.rows and result.rows[0][0] is not None
    if q["answer_type"] == "ranking":
        assert len(result.columns) >= 2
