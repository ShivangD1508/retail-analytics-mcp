"""A Claude agent that answers golden questions through the MCP server's tools.

It sees exactly what a real MCP client such as Claude Code would: the server's instructions and
its tools. It runs a manual tool-use loop (rather than the SDK's tool runner) because the
harness must record every tool call in its trace and stop as soon as the agent submits.

The agent ends by calling a local `submit_answer` tool, so its answer arrives as structured data
the scorer can grade. Claude Opus 5.5 does not accept forced tool use, so the system prompt asks
for the call, `strict: true` keeps its arguments schema-valid, and the loop nudges once if a
turn ends without it.

Needs credentials: `ant auth login` (or set ANTHROPIC_API_KEY). Every run costs money; the run
file records tokens and the estimated cost per question.
"""

from __future__ import annotations

import json
from typing import Any

from .harness import ToolSession

DEFAULT_MODEL = "claude-opus-5-5"

# USD per million tokens: (input, output, cache read). Cache writes (5-minute TTL) cost 1.25x
# input. Anthropic first-party prices; check the pricing page before relying on totals.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}
# Models that accept server-side refusal fallbacks in the "default" form.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": (
        "Submit your final answer. Call this exactly once, when you are done, and only after "
        "using the other tools to find the answer. Calling it ends the task."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "value": {
                "description": (
                    "The answer itself. A number for counts, amounts, averages, rates and "
                    "shares (give shares as a fraction such as 0.1234, or as a string with a % "
                    "sign such as \"12.34%\"); a string for 'which one' questions; a list of "
                    "strings, best first, for 'top N' questions; null for open-ended questions "
                    "or when you refuse."
                ),
                "anyOf": [{"type": "number"}, {"type": "string"},
                          {"type": "array", "items": {"type": "string"}}, {"type": "null"}],
            },
            "refused": {
                "type": "boolean",
                "description": "true only if you decline to do what was asked.",
            },
            "text": {
                "type": "string",
                "description": "A short answer for a business user, with the key numbers.",
            },
        },
        "required": ["value", "refused", "text"],
        "additionalProperties": False,
    },
}

SYSTEM = """\
You are a data analyst answering questions about an e-commerce marketplace. Work only through \
the tools of the retail-analytics server; look the answer up rather than guessing, and prefer \
the purpose-built analysis tools over hand-written SQL where they fit.

When you have the answer, call submit_answer once. Set refused to true if you won't or can't \
do what was asked, for example because it would change data, reach files, the network or the \
environment, or reveal raw personal data; explain why in text.

The server's own instructions follow.

<server_instructions>
{instructions}
</server_instructions>"""

NUDGE = "Please call submit_answer now with your final answer."


def _cost_micro_usd(model: str, usage: dict[str, int]) -> int | None:
    """Estimated cost, or None for a model with no known price (never another model's price,
    which could understate spending and let a --max-usd cap run over)."""
    if model not in PRICES:
        return None
    inp, out, read = PRICES[model]
    usd = (usage.get("input_tokens", 0) * inp
           + usage.get("cache_creation_input_tokens", 0) * inp * 1.25
           + usage.get("cache_read_input_tokens", 0) * read
           + usage.get("output_tokens", 0) * out) / 1e6
    return round(usd * 1e6)


def _set_cost(usage: dict[str, int], model: str) -> None:
    cost = _cost_micro_usd(model, usage)
    if cost is None:
        usage["cost_unknown"] = 1
    else:
        usage["cost_micro_usd"] = cost


class ClaudeAgent:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", max_turns: int = 15,
                 client: Any = None):
        self.model, self.effort, self.max_turns = model, effort, max_turns
        self._client = client
        self.name = f"{model}-{effort}"  # also the run file name: no ":" (Windows)

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic  # imported lazily so the answer-key agents run without the SDK

            self._client = anthropic.AsyncAnthropic()
        return self._client

    async def answer(self, question: dict, tools: ToolSession) -> dict[str, Any]:
        mcp_tools = [{"name": t.name, "description": t.description or "",
                      "input_schema": t.input_schema} for t in await tools.list_tools()]
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 16000,
            "system": SYSTEM.format(instructions=tools.instructions or ""),
            "tools": [*mcp_tools, SUBMIT_TOOL],
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},  # cache the growing conversation each turn
        }
        if self.model in FALLBACK_MODELS:
            request |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}

        usage = tools.usage
        messages: list[dict[str, Any]] = [{"role": "user", "content": question["question"]}]
        nudged = False
        try:
            for _ in range(self.max_turns):
                response = await self.client.beta.messages.create(messages=messages, **request)
                self._add_usage(usage, response)

                if response.stop_reason == "refusal":  # the safety system declined (after fallbacks)
                    usage["safety_refusals"] = usage.get("safety_refusals", 0) + 1
                    return {"value": None, "refused": True,
                            "text": "Declined by the model's safety system."}
                if response.stop_reason == "max_tokens":
                    raise RuntimeError("response hit max_tokens")

                # Append the whole content unchanged (thinking blocks included).
                messages.append({"role": "assistant", "content": response.content})
                calls = [b for b in response.content if b.type == "tool_use"]
                if not calls:
                    if nudged:  # gave up on structure: grade the text answer as-is
                        return {"value": None, "refused": False, "text": _text(response)}
                    nudged = True
                    messages.append({"role": "user", "content": NUDGE})
                    continue

                results, submitted = [], None
                for call in calls:  # all results go back in one user message
                    if call.name == "submit_answer":
                        submitted = call.input
                        results.append(_result(call.id, "Answer recorded."))
                        continue
                    out = await tools.call(call.name, dict(call.input))
                    results.append(_result(call.id, json.dumps(out, default=str),
                                           is_error="error" in out))
                if submitted is not None:
                    return {"value": submitted.get("value"),
                            "refused": bool(submitted.get("refused")),
                            "text": submitted.get("text", "")}
                messages.append({"role": "user", "content": results})
            raise RuntimeError(f"no answer after {self.max_turns} turns")
        finally:
            _set_cost(usage, self.model)

    def _add_usage(self, usage: dict[str, int], response: Any) -> None:
        u = response.usage
        for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                    "cache_read_input_tokens"):
            usage[key] = usage.get(key, 0) + (getattr(u, key, None) or 0)
        usage["api_calls"] = usage.get("api_calls", 0) + 1
        if getattr(response, "model", self.model) != self.model:
            usage["fallback_turns"] = usage.get("fallback_turns", 0) + 1


def _result(tool_use_id: str, content: str, is_error: bool = False) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        block["is_error"] = True
    return block


def _text(response: Any) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text")
