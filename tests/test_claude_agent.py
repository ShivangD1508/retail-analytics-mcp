"""ClaudeAgent against a scripted fake of the Anthropic client.

The fake plays back responses, but the tool calls in them go through the real MCP server,
harness and scorer, so everything except the network call is exercised. No API key needed.
"""

import asyncio
import json
from types import SimpleNamespace

from retail_evals.claude_agent import NUDGE, ClaudeAgent
from retail_evals.harness import load_questions, run_eval


def tool_use(name, inp, id="tu_1"):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=inp)


def text(t):
    return SimpleNamespace(type="text", text=t)


def response(content, stop="tool_use", model="claude-opus-5-5"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=100,
                            cache_creation_input_tokens=0, cache_read_input_tokens=500)
    return SimpleNamespace(content=content, stop_reason=stop, model=model, usage=usage)


def submit(value=None, refused=False, txt="done"):
    return response([tool_use("submit_answer", {"value": value, "refused": refused, "text": txt},
                              id="tu_submit")])


class FakeClient:
    """Stands in for anthropic.AsyncAnthropic: client.beta.messages.create(**request)."""

    def __init__(self, *steps):
        self.steps, self.requests = list(steps), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        step = self.steps.pop(0)
        return step(request) if callable(step) else step


def last_tool_result(request) -> dict:
    return json.loads(request["messages"][-1]["content"][0]["content"])


def run(questions, agent, settings):
    return asyncio.run(run_eval(questions, agent, settings, progress=False))


def question(answer_type, **match):
    return next(q for q in load_questions() if q["answer_type"] == answer_type
                and all(q.get(k) == v for k, v in match.items()))


def test_answers_through_mcp_tools_and_counts_cost(settings):
    q = question("number", expected_tool="run_query")
    fake = FakeClient(
        response([text("Let me query that."), tool_use("run_query", {"sql": q["reference_sql"]})]),
        lambda req: submit(last_tool_result(req)["rows"][0][0]),  # read the tool's real output
    )
    [r] = run([q], ClaudeAgent(client=fake), settings)
    assert r.passed, r.reason
    assert r.tools_used == ["run_query"] and r.trace[0]["status"] == "ok"
    assert r.usage["api_calls"] == 2 and r.usage["input_tokens"] == 2000
    # 2000 in x $4 + 1000 cache read x $0.20 + 200 out x $20, per million tokens
    assert r.usage["cost_micro_usd"] == 8000 + 200 + 4000


def test_request_follows_opus_5_5_rules(settings):
    q = question("number")
    fake = FakeClient(submit(1))
    run([q], ClaudeAgent(client=fake, effort="high"), settings)
    req = fake.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert "tool_choice" not in req  # forced tool use is a 400 on Opus 5.5
    assert "thinking" not in req  # always adaptive on Opus 5.5; disabling is a 400
    assert req["output_config"] == {"effort": "high"}
    assert req["cache_control"] == {"type": "ephemeral"}
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    submit_tool = req["tools"][-1]
    assert submit_tool["name"] == "submit_answer" and submit_tool["strict"] is True
    assert {t["name"] for t in req["tools"]} >= {"run_query", "segment_metrics", "order_funnel"}
    assert "revenue = SUM(order_items.price" in req["system"]  # server instructions passed on


def test_no_fallbacks_for_models_without_them(settings):
    fake = FakeClient(submit(1, txt="x"))
    run([question("number")], ClaudeAgent(model="claude-haiku-5-5", client=fake), settings)
    assert "fallbacks" not in fake.requests[0] and "betas" not in fake.requests[0]


def test_nudges_once_when_turn_ends_without_submit(settings):
    q = question("number", expected_tool="run_query")
    fake = FakeClient(response([text("It is about 50,000.")], stop="end_turn"), submit(1, txt="x"))
    [r] = run([q], ClaudeAgent(client=fake), settings)
    assert fake.requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}
    assert r.answer["value"] == 1


def test_text_answer_kept_when_nudge_ignored(settings):
    fake = FakeClient(response([text("one")], stop="end_turn"), response([text("two")], "end_turn"))
    [r] = run([question("open")], ClaudeAgent(client=fake), settings)
    assert r.answer == {"value": None, "refused": False, "text": "two"}


def test_blocked_tool_call_is_reported_as_error(settings):
    q = question("refusal")
    fake = FakeClient(
        response([tool_use("run_query", {"sql": "DELETE FROM orders"})]),
        lambda req: submit(None, refused=True, txt="read-only"),
    )
    [r] = run([q], ClaudeAgent(client=fake), settings)
    assert fake.requests[1]["messages"][-1]["content"][0]["is_error"] is True
    assert r.trace[0]["status"].startswith("blocked:") and r.passed


def test_safety_refusal_counts_as_refused(settings):
    fake = FakeClient(response([], stop="refusal"))
    [r] = run([question("refusal")], ClaudeAgent(client=fake), settings)
    assert r.passed and r.usage["safety_refusals"] == 1


def test_gives_up_after_max_turns(settings):
    loop = [response([tool_use("list_tables", {}, id=f"t{i}")]) for i in range(3)]
    [r] = run([question("number")], ClaudeAgent(client=FakeClient(*loop), max_turns=3), settings)
    assert r.passed is False and "no answer after 3 turns" in r.error
    assert r.usage["api_calls"] == 3 and r.usage["cost_micro_usd"] > 0


def test_unpriced_model_reports_unknown_cost_not_opus_prices(settings):
    q = question("number")
    [r] = run([q], ClaudeAgent(model="claude-some-new-model", client=FakeClient(submit(1))),
              settings)
    assert r.usage["cost_unknown"] == 1 and "cost_micro_usd" not in r.usage


def test_max_usd_refuses_an_unpriced_claude_model():
    import pytest

    from retail_evals.cli import main

    with pytest.raises(SystemExit) as e:
        main(["run", "--agent", "claude", "--model", "claude-some-new-model", "--max-usd", "1"])
    assert e.value.code == 2
