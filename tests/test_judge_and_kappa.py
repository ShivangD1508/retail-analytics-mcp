"""LLM judge (with a scripted fake client), Cohen's kappa, blind labelling, agreement."""

import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from retail_evals.agents import SqlAnswerKey
from retail_evals.harness import load_questions, run_eval
from retail_evals.judge import Judge, build_prompt, judge_run, pick_calibration
from retail_evals.labels import agreement, answer_sha, format_agreement, label_run, load_labels
from retail_evals.stats import bootstrap_ci, cohen_kappa, interpret_kappa

# --------------------------------------------------------------------------- kappa


def test_kappa_textbook_example():
    # observed agreement 3/4; chance agreement (2*1 + 2*3) / 16 = 0.5 -> kappa 0.5
    k = cohen_kappa(["p", "p", "f", "f"], ["p", "f", "f", "f"])
    assert k["agreement"] == 0.75 and k["kappa"] == 0.5
    assert k["confusion"] == {"f/f": 2, "p/f": 1, "p/p": 1}


def test_kappa_perfect_and_chance():
    assert cohen_kappa(list("ppff"), list("ppff"))["kappa"] == 1.0
    # A judge that always says pass on a 90%-pass set: 90% agreement, kappa 0 (no information)
    truth = ["p"] * 9 + ["f"]
    k = cohen_kappa(["p"] * 10, truth)
    assert k["agreement"] == 0.9 and k["kappa"] == 0.0


def test_kappa_undefined_and_bands():
    assert cohen_kappa(["p", "p"], ["p", "p"])["kappa"] is None
    assert cohen_kappa([], [])["n"] == 0
    assert interpret_kappa(None).startswith("undefined")
    assert [interpret_kappa(k) for k in (-0.1, 0.1, 0.3, 0.5, 0.7, 0.9)] == [
        "poor", "slight", "fair", "moderate", "substantial", "almost perfect"]
    with pytest.raises(ValueError):
        cohen_kappa(["p"], [])


def test_bootstrap_ci_brackets_the_estimate():
    data = [1] * 70 + [0] * 30
    lo, hi = bootstrap_ci(data, lambda s: sum(s) / len(s), seed=1)
    assert lo < 0.7 < hi and hi - lo < 0.25
    assert bootstrap_ci(data, lambda s: sum(s) / len(s), seed=1) == (lo, hi)  # reproducible


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def run(settings):
    """A saved-run dict from the SQL answer key: open, number, label and guardrail answers."""
    qs = load_questions()
    picked = ([q for q in qs if q["answer_type"] == "open"][:4]
              + [q for q in qs if q["answer_type"] == "number"][:8]
              + [q for q in qs if q["answer_type"] in ("label", "refusal")][:4])
    results = asyncio.run(run_eval(picked, SqlAnswerKey(), settings, progress=False))
    return {"meta": {"agent": "answer-key-sql", "n_questions": len(results)},
            "results": [asdict(r) for r in results]}


def verdict_response(verdict, rationale="because", stop="end_turn"):
    usage = SimpleNamespace(input_tokens=2000, output_tokens=50, cache_creation_input_tokens=0,
                            cache_read_input_tokens=0)
    text = json.dumps({"rationale": rationale, "verdict": verdict})
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                           usage=usage, model="claude-opus-5-5")


class FakeClient:
    def __init__(self, fn):
        self.fn, self.requests = fn, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        self.requests.append(request)
        return self.fn(request)


# --------------------------------------------------------------------------- judge


def test_prompt_shows_reference_tool_output_and_answer(run):
    r = next(r for r in run["results"] if r["answer_type"] == "open" and r["gold"])
    p = build_prompt(r)
    assert r["question"] in p and "<reference_data>" in p
    assert "run_query(" in p and r["trace"][0]["output"][:50] in p  # what the tool returned
    assert "<analyst_answer>" in p


def test_judge_sets_open_verdicts_and_only_records_calibration(run):
    fake = FakeClient(lambda req: verdict_response("pass"))
    before = {r["id"]: r["passed"] for r in run["results"]}
    counts = asyncio.run(judge_run(run, Judge(client=fake), calibrate=4))
    assert counts == {"open": 4, "calibration": 4}
    for r in run["results"]:
        if r["answer_type"] == "open":
            assert r["passed"] is True and r["reason"].startswith("judge:")
        else:  # calibration items keep the rule verdict; the judge's view is stored alongside
            assert r["passed"] == before[r["id"]]
    req = fake.requests[0]
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["output_config"]["effort"] == "medium" and req["fallbacks"] == "default"
    assert "tool_choice" not in req and "thinking" not in req
    # already-judged items are skipped on a second pass
    assert asyncio.run(judge_run(run, Judge(client=fake), calibrate=4)) == {
        "open": 0, "calibration": 0}


def test_judge_refusal_and_errors_leave_items_unscored(run):
    def boom(req):
        raise RuntimeError("network down")

    asyncio.run(judge_run(run, Judge(client=FakeClient(boom))))
    opened = [r for r in run["results"] if r["answer_type"] == "open"]
    assert all(r["passed"] is None and "network down" in r["judge"]["rationale"] for r in opened)
    asyncio.run(judge_run(run, Judge(client=FakeClient(
        lambda req: verdict_response("pass", stop="refusal"))), rejudge=True))
    assert all(r["passed"] is None for r in opened)


def test_calibration_sample_balances_pass_and_fail():
    results = [{"id": f"q{i:03d}", "answer_type": "number", "answer": {}, "passed": i < 90}
               for i in range(100)]
    picked = pick_calibration(results, 20)
    assert len(picked) == 20 and sum(not r["passed"] for r in picked) == 10


# --------------------------------------------------------------------------- labels + agreement


def scripted(*answers):
    it = iter(answers)
    return lambda prompt: next(it)


def test_blind_labelling_saves_resumes_and_hides_verdicts(run, tmp_path):
    asyncio.run(judge_run(run, Judge(client=FakeClient(lambda r: verdict_response("fail"))),
                          calibrate=4))
    path, shown = tmp_path / "labels.jsonl", []
    n = label_run(run, path, input_fn=scripted("p", "", "x", "f", "wrong number", "q"),
                  print_fn=shown.append)
    assert n == 2 and len(load_labels(path)) == 2
    assert not any("verdict" in s or "judge" in s for s in shown)  # labelling is blind
    # resuming skips what is already labelled
    n2 = label_run(run, path, input_fn=scripted("s", "q"), print_fn=shown.append)
    assert n2 == 0 and len(load_labels(path)) == 2


def test_label_does_not_carry_over_to_a_changed_answer(run):
    r = run["results"][0]
    sha = answer_sha(r)
    r["answer"] = {**r["answer"], "text": "something else"}
    assert answer_sha(r) != sha


def test_agreement_between_judge_rules_and_human(run, tmp_path):
    asyncio.run(judge_run(run, Judge(client=FakeClient(lambda r: verdict_response("pass"))),
                          calibrate=6))
    labels = {(r["id"], answer_sha(r)): "pass" for r in run["results"] if r.get("judge")}
    rows = {row["name"]: row for row in agreement(run, labels)}
    jr = rows["judge vs rule scorer (calibration)"]
    assert jr["n"] == 6 and jr["agreement"] == 1.0  # answer-key answers are all correct
    assert rows["judge vs human"]["n"] == len(labels)
    text = format_agreement(list(rows.values()))
    assert "judge vs human" in text and "kappa" in text
