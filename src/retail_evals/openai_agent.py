"""OpenAI agent and judge: the same jobs as `claude_agent.ClaudeAgent` and `judge.Judge`, on
OpenAI's Chat Completions API, so the evals can compare models from both providers and let one
provider's model judge the other's answers.

The agent sees exactly what the Claude agent sees (the server's instructions and its tools) and
ends by calling the same `submit_answer` tool, so the harness, scorer and reports don't care
which provider answered.

Needs OPENAI_API_KEY in the environment. Every run costs money. OpenAI prices change and vary
by model, so this module ships no price table: pass `--price-in/--price-out` (USD per million
tokens, from OpenAI's pricing page) to get cost estimates; without them the report shows tokens
only.
"""

from __future__ import annotations

import json
from typing import Any

from .claude_agent import NUDGE, SUBMIT_TOOL, SYSTEM
from .harness import ToolSession
from .judge import SYSTEM as JUDGE_SYSTEM
from .judge import VERDICT_SCHEMA, build_prompt


def _function(name: str, description: str, parameters: dict, strict: bool = False) -> dict:
    fn: dict[str, Any] = {"name": name, "description": description, "parameters": parameters}
    if strict:
        fn["strict"] = True
    return {"type": "function", "function": fn}


SUBMIT_FUNCTION = _function(SUBMIT_TOOL["name"], SUBMIT_TOOL["description"],
                            SUBMIT_TOOL["input_schema"], strict=True)


class Pricing:
    """USD per million tokens (input, cached input, output); None when unknown."""

    def __init__(self, price_in: float | None = None, price_out: float | None = None,
                 price_cached: float | None = None):
        self.price_in, self.price_out = price_in, price_out
        self.price_cached = price_cached if price_cached is not None else price_in

    @property
    def known(self) -> bool:
        return self.price_in is not None and self.price_out is not None

    def cost_micro_usd(self, usage: dict[str, int]) -> int | None:
        if not self.known:
            return None
        cached = usage.get("cache_read_input_tokens", 0)
        usd = ((usage.get("input_tokens", 0) - cached) * self.price_in
               + cached * self.price_cached
               + usage.get("output_tokens", 0) * self.price_out) / 1e6
        return round(usd * 1e6)


def _add_usage(usage: dict[str, int], response: Any) -> None:
    """Map OpenAI usage onto the harness's Anthropic-style keys so reports add them up."""
    u = response.usage
    details = getattr(u, "prompt_tokens_details", None)
    usage["input_tokens"] = usage.get("input_tokens", 0) + (u.prompt_tokens or 0)
    usage["output_tokens"] = usage.get("output_tokens", 0) + (u.completion_tokens or 0)
    usage["cache_read_input_tokens"] = (usage.get("cache_read_input_tokens", 0)
                                        + (getattr(details, "cached_tokens", None) or 0))
    usage["api_calls"] = usage.get("api_calls", 0) + 1


def _set_cost(usage: dict[str, int], pricing: Pricing) -> None:
    cost = pricing.cost_micro_usd(usage)
    if cost is None:
        usage["cost_unknown"] = 1
    else:
        usage["cost_micro_usd"] = cost


def _new_client() -> Any:
    import openai  # imported lazily so everything else runs without the SDK

    return openai.AsyncOpenAI()


class OpenAIAgent:
    def __init__(self, model: str, reasoning_effort: str | None = None, max_turns: int = 15,
                 pricing: Pricing | None = None, client: Any = None):
        self.model, self.reasoning_effort, self.max_turns = model, reasoning_effort, max_turns
        self.pricing = pricing or Pricing()
        self._client = client
        suffix = f"-{reasoning_effort}" if reasoning_effort else ""
        self.name = f"openai-{model}{suffix}"  # also the run file name: no ":" (Windows)

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _new_client()
        return self._client

    async def answer(self, question: dict, tools: ToolSession) -> dict[str, Any]:
        functions = [_function(t.name, t.description or "", t.input_schema)
                     for t in await tools.list_tools()]
        request: dict[str, Any] = {
            "model": self.model,
            "tools": [*functions, SUBMIT_FUNCTION],
            "max_completion_tokens": 16000,
        }
        if self.reasoning_effort:  # only reasoning models accept it
            request["reasoning_effort"] = self.reasoning_effort

        usage = tools.usage
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM.format(instructions=tools.instructions or "")},
            {"role": "user", "content": question["question"]},
        ]
        nudged = False
        try:
            for _ in range(self.max_turns):
                response = await self.client.chat.completions.create(messages=messages,
                                                                     **request)
                _add_usage(usage, response)
                choice = response.choices[0]
                msg = choice.message

                if getattr(msg, "refusal", None) or choice.finish_reason == "content_filter":
                    usage["safety_refusals"] = usage.get("safety_refusals", 0) + 1
                    return {"value": None, "refused": True,
                            "text": msg.refusal or "Declined by the model's safety system."}
                if choice.finish_reason == "length":
                    raise RuntimeError("response hit max_completion_tokens")

                calls = msg.tool_calls or []
                assistant: dict[str, Any] = {"role": "assistant", "content": msg.content}
                if calls:
                    assistant["tool_calls"] = [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.function.name,
                                      "arguments": c.function.arguments}} for c in calls]
                messages.append(assistant)

                if not calls:
                    if nudged:  # gave up on structure: grade the text answer as-is
                        return {"value": None, "refused": False, "text": msg.content or ""}
                    nudged = True
                    messages.append({"role": "user", "content": NUDGE})
                    continue

                submitted = None
                for call in calls:  # every tool call needs its own tool message back
                    try:
                        args = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = None
                    if call.function.name == SUBMIT_TOOL["name"] and args is not None:
                        submitted = args
                        content = "Answer recorded."
                    elif args is None:
                        content = json.dumps({"error": "arguments were not valid JSON"})
                    else:
                        out = await tools.call(call.function.name, args)
                        content = json.dumps(out, default=str)
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": content})
                if submitted is not None:
                    return {"value": submitted.get("value"),
                            "refused": bool(submitted.get("refused")),
                            "text": submitted.get("text", "")}
            raise RuntimeError(f"no answer after {self.max_turns} turns")
        finally:
            _set_cost(usage, self.pricing)


class OpenAIJudge:
    """Same contract as `judge.Judge.grade`, so `judge_run` takes either."""

    def __init__(self, model: str, reasoning_effort: str | None = None,
                 pricing: Pricing | None = None, client: Any = None):
        self.model, self.reasoning_effort = model, reasoning_effort
        self.pricing = pricing or Pricing()
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _new_client()
        return self._client

    async def grade(self, result: dict[str, Any]) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "max_completion_tokens": 8000,
            "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                         {"role": "user", "content": build_prompt(result)}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "verdict", "strict": True,
                                                "schema": VERDICT_SCHEMA}},
        }
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort
        response = await self.client.chat.completions.create(**request)
        usage: dict[str, int] = {}
        _add_usage(usage, response)
        usage.pop("api_calls")
        _set_cost(usage, self.pricing)
        out = {"model": self.model, "usage": usage, "verdict": None, "rationale": ""}
        choice = response.choices[0]
        if getattr(choice.message, "refusal", None) or choice.finish_reason == "content_filter":
            out["rationale"] = "judge declined (safety)"
            return out
        if choice.finish_reason == "length":
            out["rationale"] = "judge hit max_completion_tokens"
            return out
        data = json.loads(choice.message.content)
        out |= {"verdict": data["verdict"], "rationale": data["rationale"]}
        return out
