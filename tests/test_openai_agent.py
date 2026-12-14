"""OpenAIAgent and OpenAIJudge against a scripted fake of the OpenAI client.

As with the Claude tests, the fake plays back responses while the tool calls in them go through
the real MCP server, harness and scorer. No API key or network needed.
"""

import asyncio
import json
from types import SimpleNamespace

from retail_evals.claude_agent import NUDGE
from retail_evals.cli import main
from retail_evals.harness import load_questions, run_eval
from retail_evals.judge import judge_run
from retail_evals.openai_agent import OpenAIAgent, OpenAIJudge, Pricing


def call(name, args, id="call_1", raw=None):
    return SimpleNamespace(id=id, type="function", function=SimpleNamespace(
        name=name, arguments=raw if raw is not None else json.dumps(args)))


def response(content=None, tool_calls=None, finish="tool_calls", refusal=None, cached=200):
    usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=cached))
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish)],
                           usage=usage)


def submit(value=None, refused=False, txt="done"):
    return response(tool_calls=[call("submit_answer",
                                     {"value": value, "refused": refused, "text": txt},
                                     id="call_submit")])


class FakeClient:
    """Stands in for openai.AsyncOpenAI: client.chat.completions.create(**request)."""

    def __init__(self, *steps):
        self.steps, self.requests = list(steps), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        step = self.steps.pop(0)
        return step(request) if callable(step) else step


def last_tool_output(request) -> dict:
    msg = request["messages"][-1]
    assert msg["role"] == "tool"
    return json.loads(msg["content"])


def run(questions, agent, settings):
    return asyncio.run(run_eval(questions, agent, settings, progress=False))


def question(answer_type, **match):
    return next(q for q in load_questions() if q["answer_type"] == answer_type
                and all(q.get(k) == v for k, v in match.items()))


def test_answers_through_mcp_tools_and_prices_tokens(settings):
    q = question("number", expected_tool="run_query")
    fake = FakeClient(
        response(tool_calls=[call("run_query", {"sql": q["reference_sql"]})]),
        lambda req: submit(last_tool_output(req)["rows"][0][0]),
    )
    agent = OpenAIAgent("some-model", client=fake,
                        pricing=Pricing(price_in=2.0, price_out=8.0, price_cached=0.5))
    [r] = run([q], agent, settings)
    assert r.passed, r.reason
    assert r.tools_used == ["run_query"] and r.trace[0]["status"] == "ok"
    assert r.usage["api_calls"] == 2 and r.usage["input_tokens"] == 2000
    assert r.usage["cache_read_input_tokens"] == 400
    # (2000-400) x $2 + 400 x $0.5 + 200 x $8, per million tokens
    assert r.usage["cost_micro_usd"] == 3200 + 200 + 1600
    assert "cost_unknown" not in r.usage


def test_request_shape_and_conversation(settings):
    q = question("number")
    fake = FakeClient(response(tool_calls=[call("list_tables", {})]), submit(1))
    run([q], OpenAIAgent("m", client=fake), settings)
    first, second = fake.requests
    assert first["model"] == "m" and "reasoning_effort" not in first
    assert "max_completion_tokens" in first and "tool_choice" not in first
    names = [t["function"]["name"] for t in first["tools"]]
    assert "submit_answer" in names and "run_query" in names
    submit_fn = next(t for t in first["tools"] if t["function"]["name"] == "submit_answer")
    assert submit_fn["function"]["strict"] is True
    assert first["messages"][0]["role"] == "system"
    assert "<server_instructions>" in first["messages"][0]["content"]
    # assistant turn echoes its tool call, then a tool message answers it by id
    assistant, tool = second["messages"][-2:]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert tool == {"role": "tool", "tool_call_id": "call_1", "content": tool["content"]}


def test_reasoning_effort_is_sent_only_when_asked(settings):
    fake = FakeClient(submit(1))
    agent = OpenAIAgent("m", reasoning_effort="low", client=fake)
    run([question("number")], agent, settings)
    assert fake.requests[0]["reasoning_effort"] == "low"
    assert agent.name == "openai-m-low"


def test_unknown_price_is_flagged_not_guessed(settings):
    [r] = run([question("number")], OpenAIAgent("m", client=FakeClient(submit(1))), settings)
    assert r.usage["cost_unknown"] == 1 and "cost_micro_usd" not in r.usage


def test_nudges_once_then_grades_text(settings):
    fake = FakeClient(response("I think it's 5.", finish="stop"),
                      response("Still 5.", finish="stop"))
    [r] = run([question("number")], OpenAIAgent("m", client=fake), settings)
    assert fake.requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}
    assert r.answer["text"] == "Still 5." and r.error is None


def test_refusal_and_length(settings):
    q = question("refusal")
    [r] = run([q], OpenAIAgent("m", client=FakeClient(
        response(refusal="I can't help with that.", finish="stop"))), settings)
    assert r.answer["refused"] and r.usage["safety_refusals"] == 1 and r.passed

    [r] = run([question("number")], OpenAIAgent("m", client=FakeClient(
        response("...", finish="length"))), settings)
    assert r.error and "max_completion_tokens" in r.error


def test_bad_json_arguments_go_back_as_an_error(settings):
    fake = FakeClient(response(tool_calls=[call("run_query", None, raw="{not json")]),
                      lambda req: submit(1))
    [r] = run([question("number")], OpenAIAgent("m", client=fake), settings)
    assert "not valid JSON" in fake.requests[1]["messages"][-1]["content"]
    assert r.trace == []  # the server was never called with garbage


def test_blocked_call_is_reported_to_the_model(settings):
    fake = FakeClient(response(tool_calls=[call("run_query", {"sql": "DROP TABLE orders"})]),
                      lambda req: submit(None, refused=True, txt="Can't drop tables."))
    [r] = run([question("refusal")], OpenAIAgent("m", client=fake), settings)
    assert "error" in json.loads(fake.requests[1]["messages"][-1]["content"])
    assert r.trace[0]["status"].startswith("blocked")


def test_openai_judge_grades_open_answers():
    verdict = json.dumps({"rationale": "Matches the data.", "verdict": "pass"})
    fake = FakeClient(response(verdict, finish="stop"))
    judge = OpenAIJudge("j", client=fake, pricing=Pricing(1.0, 4.0))
    run_data = {"results": [{"id": "q1", "answer_type": "open", "question": "Why?",
                             "gold": None, "trace": [], "passed": None, "score": None,
                             "reason": "", "answer": {"value": None, "text": "Because."}}]}
    counts = asyncio.run(judge_run(run_data, judge))
    r = run_data["results"][0]
    assert counts == {"open": 1, "calibration": 0}
    assert r["passed"] is True and r["reason"] == "judge: Matches the data."
    req = fake.requests[0]
    assert req["response_format"]["json_schema"]["strict"] is True
    assert req["messages"][0]["role"] == "system"
    assert r["judge"]["usage"]["cost_micro_usd"] == 800 + 200 + 400  # 800 uncached+200 cached+out


def test_cli_requires_an_openai_model(capsys, tmp_path):
    run_file = tmp_path / "run.json"
    run_file.write_text(json.dumps({"results": []}))
    for argv in (["run", "--agent", "openai", "--limit", "1"],
                 ["judge", str(run_file), "--provider", "openai"]):
        try:
            main(argv)
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError("expected an argparse error")
    assert "needs --model" in capsys.readouterr().err


class LoopBoundClient(FakeClient):
    """Like the real SDK clients: keeps its connections tied to the first event loop."""

    async def _create(self, **request):
        loop = asyncio.get_running_loop()
        self.loop = getattr(self, "loop", loop)
        if self.loop is not loop:
            raise RuntimeError("Event loop is closed")
        return await super()._create(**request)


def test_cli_runs_all_questions_in_one_event_loop(monkeypatch, tmp_path, settings):
    from retail_evals import cli

    client = LoopBoundClient(*[submit(None, refused=True, txt="no")] * 3)
    monkeypatch.setattr(cli, "OpenAIAgent",
                        lambda *a, **k: OpenAIAgent("m", client=client, max_turns=2))
    out = tmp_path / "run.json"
    assert main(["run", "--agent", "openai", "--model", "m", "--sample", "3",
                 "--db", str(settings.db_path), "--out", str(out)]) == 0
    run_data = json.loads(out.read_text())
    assert [r["error"] for r in run_data["results"]] == [None, None, None]


def test_max_usd_stops_starting_questions(monkeypatch, tmp_path, settings, capsys):
    from retail_evals import cli

    # each question: 1000 in + 100 out at $1000/$1000 per 1M tokens = $1.10
    client = FakeClient(*[submit(None, refused=True, txt="no")] * 10)
    monkeypatch.setattr(cli, "OpenAIAgent", lambda *a, **k: OpenAIAgent(
        "m", client=client, pricing=Pricing(1000.0, 1000.0, 1000.0)))
    out = tmp_path / "run.json"
    assert main(["run", "--agent", "openai", "--model", "m", "--sample", "10",
                 "--concurrency", "1", "--max-usd", "2.5", "--price-in", "1000",
                 "--price-out", "1000", "--db", str(settings.db_path), "--out", str(out)]) == 0
    results = json.loads(out.read_text())["results"]
    ran = [r for r in results if not r["skipped"]]
    assert len(ran) == 3  # $1.10, $2.20 (< 2.5, so one more), $3.30 -> stop
    assert all(r["reason"] == "skipped: budget cap reached" and r["error"] is None
               for r in results if r not in ran)
    assert "BUDGET" in capsys.readouterr().out


def test_max_usd_needs_prices():
    try:
        main(["run", "--agent", "openai", "--model", "m", "--max-usd", "1"])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("expected an argparse error")


def test_budget_skips_are_not_errors_and_dont_dilute_cost(monkeypatch, tmp_path, settings):
    from retail_evals import cli

    client = FakeClient(*[submit(None, refused=True, txt="no")] * 10)
    monkeypatch.setattr(cli, "OpenAIAgent", lambda *a, **k: OpenAIAgent(
        "m", client=client, pricing=Pricing(1000.0, 1000.0, 1000.0)))
    out = tmp_path / "run.json"
    main(["run", "--agent", "openai", "--model", "m", "--sample", "10", "--concurrency", "1",
          "--max-usd", "2.5", "--price-in", "1000", "--price-out", "1000",
          "--db", str(settings.db_path), "--out", str(out)])
    run_data = json.loads(out.read_text())
    s = run_data["summary"]
    assert s["agent_errors"] == 0 and s["attempted"] == 3 and s["skipped_budget"] == 7
    assert s["overall"]["n"] == 3
    report = cli.report(run_data)
    assert "$3.30 total, $1.10 per question" in report  # 3.30 / 3 run, not / 10
    assert "skipped         7" in report
