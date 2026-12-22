"""Keeping `input + max_tokens` inside the model's context window.

A provider request carries two token budgets that share one window: the
prompt (everything in `messages`) and `max_tokens` (room reserved for the
answer). The prompt grows with every turn — tool results especially — while
`max_tokens` is a fixed number in `provider_config`. So a setting that was
fine at turn 1 silently becomes an overflow at turn N: the input has grown
into the space the answer was supposed to use.

What the provider does then depends on the model (see the facts below):
Claude 4.5+ accepts the request but stops with
`stop_reason: "model_context_window_exceeded"` — you paid for the call and
got no answer — and earlier models reject it outright. Either way the turn
is lost.

The fix is an `ON_COUNT_TOKENS` hook. It fires once per loop iteration
BEFORE that iteration's first `provider.create()` call and hands the hook
the LIVE `settings` dict (the exact kwargs the provider is about to receive),
the LIVE `messages` list, and the `provider` itself so it can be asked to
count. The hook measures the prompt and clamps
`settings["max_tokens"]` in place to `context_window - input_tokens`, so the
sum can never exceed the window. `trigger()` discards return values — a hook
can only act by mutating what it was handed.

This is "shrink the output to fit", not "shrink the input". When the input
alone is larger than the window there is nothing left to reserve and no
`max_tokens` can rescue the request; the hook then raises `ValueError` so
the loop fails loudly instead of sending a prompt the provider will reject.

The scenario, in numbers:
  context window              1,000,000 tokens
  output cap (max_tokens)       260,000 tokens
  input budget   = 1,000,000 - 260,000 = 740,000 tokens
While the prompt is at or under 740,000 there is room for the full
260,000-token answer, so `max_tokens` stays at the cap. Past 740,000 the
headroom (1,000,000 - input) is below 260,000 and `max_tokens` is shrunk
to exactly that headroom, every turn, before the API is called.

Verified facts (Anthropic, "Manage context windows",
https://platform.claude.com/docs/en/build-with-claude/context-windows):
  - Input tokens alone exceeding the context window -> HTTP 400
    invalid_request_error, "prompt is too long" — on every model.
  - `input + max_tokens` exceeding the window -> on Claude 4.5+ the API
    ACCEPTS the request and generation stops with
    `stop_reason: "model_context_window_exceeded"`.
  - Earlier models instead return a validation error for the same request.
  - Anthropic recommends the token counting API to estimate usage before
    sending a request.
Both outcomes waste the turn; clamping `max_tokens` avoids both.

The hook asks the PROVIDER to count — `await provider.count_tokens(...)` — so
what it measures is whatever the provider's own counting API returns (on a
real provider, the server's count of exactly what `create()` would send).
coreouto itself never counts on its own; a hook decides when to ask.

The mock provider here counts with a deterministic local estimator (a fixed
tokens-per-character ratio, no tokenizer) so the example runs offline with
identical numbers on every run. A real provider (Anthropic, OpenAI Responses,
Gemini) returns its own count through the same method — the hook's shape does
change. (OpenAI Chat Completions has no counting API: `count_tokens` is absent
there and `getattr` returns `None`.)

Run with:
    python examples/35_context_window_budget.py
"""

from __future__ import annotations

import asyncio
import json
import math

import coreouto as co
from coreouto._types import ErrorRule, LLMResponse, Message, TextBlock, ToolCall, Usage

CONTEXT_WINDOW = 1_000_000  # tokens the model can see (input + output)
OUTPUT_CAP = 260_000  # configured max_tokens: the largest answer we request
INPUT_BUDGET = CONTEXT_WINDOW - OUTPUT_CAP  # 740,000: above this, the clamp engages
MIN_MAX_TOKENS = 1_000  # never request less than this, even when nearly full
TOKENS_PER_CHAR = 0.2  # deterministic estimator: 1 token per 5 characters
CHUNK_TOKENS = 130_000  # each tool result adds this many tokens to the prompt
TOOL_CALLS_BEFORE_ANSWER = 7  # call 7 crosses the 740,000 input budget


def _estimate_tokens(messages: list[Message]) -> int:
    """The mock provider's offline stand-in for a real counting API.

    Only the mock below uses this. A real provider answers `count_tokens()`
    with the server's own count, and the hook never sees the difference.

    Counts str content, the text of `TextBlock`s inside a list content, and
    the JSON of every tool-call's arguments. Images, documents, video and
    audio carry no text, so they contribute nothing here.
    """
    total = 0
    for m in messages:
        if isinstance(m.content, str):
            total += math.ceil(len(m.content) * TOKENS_PER_CHAR)
        else:
            for block in m.content:
                if isinstance(block, TextBlock):
                    total += math.ceil(len(block.text) * TOKENS_PER_CHAR)
        for tc in m.tool_calls or []:
            total += math.ceil(len(json.dumps(tc.arguments)) * TOKENS_PER_CHAR)
    return total


class Fake400Error(Exception):
    """Stand-in for a provider SDK's HTTP 400 (e.g. anthropic.BadRequestError)."""

    status_code = 400


class WindowedProviderMock:
    """Offline provider with a hard context window and the documented failures.

    Imitates the behavior described in the module docstring:
      - input tokens alone over the window -> raise Fake400Error
        ("prompt is too long"), as every model does.
      - input + max_tokens over the window -> raise the documented 400
        invalid_request_error. That is the behavior of the models before
        Claude 4.5, and it is the reaction the loop can end cleanly on. On
        Claude 4.5+ the API instead accepts the request and stops with
        `stop_reason: "model_context_window_exceeded"` and no answer — the
        same lost turn, arrived at differently. Clamping avoids both.

    Drives the loop by requesting `fetch_chunk` `tool_calls` times, then
    answers with `reply`. Records the kwargs of every create() call, and
    reports `Usage` whose prompt_tokens is the SAME measurement the hook
    made (both go through `count_tokens`), so the printed numbers are checkable
    against each other.
    """

    def __init__(self, tool_calls: int, reply: str) -> None:
        self.tool_calls = tool_calls
        self.reply = reply
        self.calls: list[dict] = []
        self.count_calls: list[dict] = []
        self.rejections = 0
        # Both 400s are unrecoverable here: end the loop instead of retrying
        # the same oversized request. Response.stop_reason becomes "failed".
        self.error_handling = [
            ErrorRule(status_code=400, reaction="terminate", message="context window exceeded")
        ]

    def format_assistant_message(self, response):
        return Message(
            role="assistant",
            content=response.content or "",
            tool_calls=list(response.tool_calls) or None,
        )

    async def count_tokens(self, messages, *, model, tools=None, system_prompt=None, **kwargs):
        """The optional provider method a hook calls to count tokens. On a real
        provider this hits the server's counting API; the mock estimates
        offline so the example needs no API key."""
        self.count_calls.append({"model": model, "tools": tools})
        return _estimate_tokens(messages)

    def format_tool_result(self, tool_call, result):
        return Message(
            role="tool",
            content=result.content,
            tool_call_id=tool_call.id,
            name=tool_call.name,
        )

    async def create(self, messages, *, model, tools=None, system_prompt=None, **kwargs):
        self.calls.append(
            {"model": model, "system_prompt": system_prompt, "tools": tools, **kwargs}
        )

        input_tokens = await self.count_tokens(messages, model=model, tools=tools)
        max_tokens = kwargs.get("max_tokens", 1024)
        if input_tokens > CONTEXT_WINDOW:
            self.rejections += 1
            raise Fake400Error(
                f"400 invalid_request_error: prompt is too long: "
                f"{input_tokens} tokens > {CONTEXT_WINDOW} maximum"
            )
        if input_tokens + max_tokens > CONTEXT_WINDOW:
            # Before Claude 4.5 this is a validation error; the terminate
            # rule above ends the loop on it (stop_reason="failed").
            self.rejections += 1
            raise Fake400Error(
                f"400 invalid_request_error: input tokens {input_tokens} + max_tokens "
                f"{max_tokens} exceed the {CONTEXT_WINDOW}-token context window"
            )

        if len(self.calls) <= self.tool_calls:
            reply: str | None = None
            tool_calls = [
                ToolCall(
                    id=f"c{len(self.calls)}", name="fetch_chunk", arguments={"n": len(self.calls)}
                )
            ]
        else:
            reply, tool_calls = self.reply, []
        completion_tokens = math.ceil(len(reply or "") * TOKENS_PER_CHAR)
        return LLMResponse(
            content=reply,
            tool_calls=tool_calls,
            usage=Usage(
                prompt_tokens=input_tokens,
                completion_tokens=completion_tokens,
                total_tokens=input_tokens + completion_tokens,
            ),
        )


def clamp_max_tokens(*, context_window: int, output_cap: int, min_max_tokens: int) -> tuple:
    """Build the ON_COUNT_TOKENS hook. Returns (hook, log) — `log` holds
    one dict per call so the run log can be printed afterwards.

    The hook counts through the PROVIDER (`await provider.count_tokens(...)`),
    so it measures what the provider's own counting API reports. coreouto
    never counts on its own — this hook is where the caller decides to."""
    log: list[dict] = []

    async def hook(*, provider, model, messages: list[Message], settings: dict, **_kwargs) -> None:
        count = getattr(provider, "count_tokens", None)
        if count is None:
            raise RuntimeError(
                f"provider {type(provider).__name__} has no count_tokens method "
                f"(OpenAI Chat Completions has none); use a provider that can count."
            )
        # `settings["model"]` wins if an earlier hook rewrote it, as in the loop.
        input_tokens = await count(messages, model=settings.get("model", model))
        headroom = context_window - input_tokens
        if headroom < min_max_tokens:
            raise ValueError(
                f"prompt is too long for the context window: {input_tokens:,} input tokens "
                f"+ at least {min_max_tokens:,} output tokens exceed the "
                f"{context_window:,}-token window (headroom {headroom:,}). Shrink the input "
                f"(compact history, drop tool output) — no max_tokens value can make this "
                f"request valid."
            )
        requested = settings.get("max_tokens", output_cap)
        settings["max_tokens"] = min(requested, headroom)
        log.append(
            {
                "input_tokens": input_tokens,
                "headroom": headroom,
                "requested": requested,
                "clamped": settings["max_tokens"],
            }
        )

    return hook, log


def make_hook() -> tuple:
    return clamp_max_tokens(
        context_window=CONTEXT_WINDOW, output_cap=OUTPUT_CAP, min_max_tokens=MIN_MAX_TOKENS
    )


@co.register_tool("fetch_chunk")
def fetch_chunk(n: int) -> str:
    """Return the n-th chunk of a (fake) large document."""
    return f"chunk {n}: " + "x" * (CHUNK_TOKENS * 5)


async def scenario_1_clamp_across_turns() -> None:
    print("=== 1: the clamp, across a growing transcript ===")
    print(f"context window {CONTEXT_WINDOW:,}, output cap {OUTPUT_CAP:,}")
    print(f"input budget = {CONTEXT_WINDOW:,} - {OUTPUT_CAP:,} = {INPUT_BUDGET:,} tokens")
    print()

    provider = WindowedProviderMock(
        tool_calls=TOOL_CALLS_BEFORE_ANSWER, reply="Done — every chunk was summarized."
    )
    co.register_provider("mock", provider)
    hook, log = make_hook()
    co.register_hook(co.ON_COUNT_TOKENS, hook)

    agent = co.Agent(
        co.AgentConfig(
            name="chat",
            model="mock-model",
            provider="mock",
            tools=["fetch_chunk"],
            provider_config={"max_tokens": OUTPUT_CAP},
        )
    )
    r = await agent.call("Summarize the document, chunk by chunk.")
    print(f"answer: {r.content!r}  stop_reason={r.stop_reason}")
    print()
    print("run log (one line per provider call):")
    for i, entry in enumerate(log, 1):
        tag = "kept" if entry["clamped"] == entry["requested"] else "CLAMPED"
        print(
            f"  call {i}: input={entry['input_tokens']:>7,}  "
            f"headroom={entry['headroom']:>7,}  "
            f"requested max_tokens={entry['requested']:>7,}  "
            f"-> max_tokens={entry['clamped']:>7,}  [{tag}]"
        )
    print()
    print("Usage.prompt_tokens the provider reported (the same measurement):")
    print("  " + ", ".join(f"{u.prompt_tokens:,}" for u in r.usage))
    print("max_tokens the provider actually received on each call:")
    print("  " + ", ".join(f"{c['max_tokens']:,}" for c in provider.calls))
    co.clear_hooks()


async def scenario_2_input_alone_over_window() -> None:
    print("=== 2: input alone over the window — the hook fails loudly ===")
    provider = WindowedProviderMock(tool_calls=0, reply="unreachable")
    co.register_provider("mock", provider)
    hook, _ = make_hook()
    co.register_hook(co.ON_COUNT_TOKENS, hook)

    oversized = Message(role="user", content="x" * 5_500_000)  # 1,100,000 tokens
    agent = co.Agent(
        co.AgentConfig(
            name="chat",
            model="mock-model",
            provider="mock",
            provider_config={"max_tokens": OUTPUT_CAP},
        )
    )
    try:
        await agent.call(history=[oversized])
    except ValueError as exc:
        print(f"  ValueError: {exc}")
    print(f"  provider calls made: {len(provider.calls)}  (the oversized prompt was never sent)")
    co.clear_hooks()


async def scenario_3_without_and_with_hook() -> None:
    print("=== 3: input + max_tokens over the window — without vs with the hook ===")
    big = Message(role="user", content="x" * 4_950_000)  # 990,000 tokens
    provider = WindowedProviderMock(tool_calls=0, reply="ok.")
    co.register_provider("mock", provider)
    agent = co.Agent(
        co.AgentConfig(
            name="chat",
            model="mock-model",
            provider="mock",
            provider_config={"max_tokens": OUTPUT_CAP},
        )
    )

    big_tokens = await provider.count_tokens([big], model="mock-model")
    print(f"  prompt: {big_tokens:,} tokens, requested max_tokens: {OUTPUT_CAP:,}")
    print("  without the hook:")
    r = await agent.call(history=[big])
    print(f"    stop_reason={r.stop_reason!r}  content={r.content!r}")
    print(f"    max_tokens the provider received: {provider.calls[-1]['max_tokens']:,}")

    print("  with the hook:")
    hook, _ = make_hook()
    co.register_hook(co.ON_COUNT_TOKENS, hook)
    r = await agent.call(history=[big])
    print(f"    stop_reason={r.stop_reason!r}  content={r.content!r}")
    print(f"    max_tokens the provider received: {provider.calls[-1]['max_tokens']:,}")
    print(f"    Usage.prompt_tokens reported: {r.usage[0].prompt_tokens:,}")
    co.clear_hooks()


async def main() -> None:
    co.clear_providers()
    co.clear_hooks()

    await scenario_1_clamp_across_turns()
    print()
    await scenario_2_input_alone_over_window()
    print()
    await scenario_3_without_and_with_hook()


if __name__ == "__main__":
    asyncio.run(main())
