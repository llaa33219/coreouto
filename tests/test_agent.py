from __future__ import annotations

import asyncio
from typing import Any

import pytest

from coreouto._types import (
    AgentConfig,
    ErrorRule,
    ImageBlock,
    Message,
    TextBlock,
    ToolCall,
    ToolResult,
)
from coreouto.agent import _DEFAULT_SYSTEM_PROMPT, Agent, MaxIterationsError
from coreouto.hooks import (
    AFTER_LLM_CALL,
    AFTER_TOOL_CALL,
    BEFORE_LLM_CALL,
    BEFORE_PROVIDER_CALL,
    BEFORE_TOOL_CALL,
    ON_COUNT_TOKENS,
    ON_FINISH,
    ON_ITERATION,
    ON_PROVIDER_ERROR,
    ON_PROVIDER_SETTINGS,
    clear_hooks,
    register_hook,
)
from coreouto.providers import clear_providers, register_provider
from coreouto.tools import clear_tools, register_tool
from tests.conftest import HookRecorder, MockLLMResponse, MockProvider


@pytest.fixture(autouse=True)
def _clean_state():
    clear_tools()
    clear_hooks()
    clear_providers()
    yield
    clear_tools()
    clear_hooks()
    clear_providers()


def _terminate_response(content: str | None = None) -> MockLLMResponse:
    """Build a text-only response that terminates the agent loop.

    Under coreouto's no-tool-call termination policy, a response with no
    tool_calls ends the loop and its text content becomes the final answer.
    The response's `stop_reason` is left as `None` so the conftest fixture
    can fill in the provider's natural end-of-turn value (`end_turn` for
    Anthropic, `stop` for OpenAI Chat, `completed` for OpenAI Responses,
    `STOP` for Gemini).
    """
    return MockLLMResponse(content=content or "")


async def test_finish_tool_terminates_loop_with_content_as_final_answer():
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", max_iterations=10))
    response = await agent.call("hello")

    # A text-only response terminates the loop; the response content is the
    # final answer. There is no `finish` tool call.
    assert response.content == "done"
    assert response.iterations == 1
    assert response.stop_reason == "finish"
    assert len(response.messages) == 3
    assert response.messages[0].role == "system"
    assert response.messages[1].role == "user"
    assert response.messages[1].content == "hello"
    assert response.messages[2].role == "assistant"
    assert response.messages[2].content == "done"
    assert response.messages[2].tool_calls is None


async def test_multi_iteration_tool_then_text():
    side_effect: list[str] = []

    @register_tool("echo")
    def echo(msg: str) -> str:
        side_effect.append(msg)
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}])
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["echo"]))
    response = await agent.call("hello")

    assert side_effect == ["hi"]
    assert response.content == "done"
    assert response.iterations == 2


async def test_multi_iteration_two_tools_in_one_response():
    calls: list[tuple[str, str]] = []

    @register_tool("tool_a")
    def tool_a(x: str) -> str:
        calls.append(("a", x))
        return f"a-{x}"

    @register_tool("tool_b")
    def tool_b(y: str) -> str:
        calls.append(("b", y))
        return f"b-{y}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[
                {"id": "tc1", "name": "tool_a", "arguments": {"x": "1"}},
                {"id": "tc2", "name": "tool_b", "arguments": {"y": "2"}},
            ]
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["tool_a", "tool_b"]))
    response = await agent.call("hello")

    assert calls == [("a", "1"), ("b", "2")]
    assert response.iterations == 2


async def test_max_iterations_error():
    @register_tool("think")
    def think() -> str:
        return "thought"

    provider = MockProvider()
    for _ in range(3):
        provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "think", "arguments": {}}]))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(name="test", model="m", provider="mock", max_iterations=2, tools=["think"])
    )
    with pytest.raises(
        MaxIterationsError,
        match=r"max_iterations \(2\) reached without terminating the loop",
    ):
        await agent.call("hello")


async def test_system_prompt_injected_as_first_message():
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", system_prompt="you are X"))
    response = await agent.call("hello")

    assert response.content == "done"
    first_call = provider.calls[0]
    messages = first_call["messages"]
    assert messages[0].role == "system"
    assert messages[0].content == "you are X"
    assert messages[1].role == "user"
    assert messages[1].content == "hello"


async def test_hook_firing_order():
    recorder = HookRecorder()
    factory = recorder.make()

    for event in [
        BEFORE_LLM_CALL,
        AFTER_LLM_CALL,
        ON_ITERATION,
        BEFORE_TOOL_CALL,
        AFTER_TOOL_CALL,
        ON_FINISH,
    ]:
        register_hook(event, factory(event))

    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}])
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["echo"]))
    await agent.call("hello")

    events = [e[0] for e in recorder.events]
    expected = [
        BEFORE_LLM_CALL,
        AFTER_LLM_CALL,
        ON_ITERATION,
        BEFORE_TOOL_CALL,
        AFTER_TOOL_CALL,
        BEFORE_LLM_CALL,
        AFTER_LLM_CALL,
        ON_ITERATION,
        ON_FINISH,
    ]
    assert events == expected


# ---------------------------------------------------------------------------
# ON_PROVIDER_SETTINGS / BEFORE_PROVIDER_CALL
# ---------------------------------------------------------------------------


async def test_on_provider_settings_sees_fully_merged_settings():
    observed: list[dict[str, object]] = []

    def hook(*, settings: object, **kwargs: object) -> None:
        observed.append(dict(settings))

    register_hook(ON_PROVIDER_SETTINGS, hook)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("openai", provider)
    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="openai",
            system_prompt="you are X",
            provider_config={"temperature": 0.5},
            provider_passthrough={"top_logprobs": 5},
        )
    )
    await agent.call("hello")

    assert len(observed) == 1
    # The normalized provider_config and the passthrough are merged, and
    # coreouto's own `system_prompt` key is present (its value is None because
    # the prompt itself travels as messages[0]).
    assert observed[0] == {
        "system_prompt": None,
        "temperature": 0.5,
        "top_logprobs": 5,
    }


async def test_on_provider_settings_is_a_read_only_snapshot():
    observed: list[object] = []

    def observer(*, settings: object, **kwargs: object) -> None:
        observed.append(settings)
        with pytest.raises(TypeError):
            settings["temperature"] = 9  # type: ignore[index]

    def mutator(*, settings: dict[str, object], **kwargs: object) -> None:
        settings["temperature"] = 0.1

    register_hook(ON_PROVIDER_SETTINGS, observer)
    register_hook(BEFORE_PROVIDER_CALL, mutator)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(
        AgentConfig(name="test", model="m", provider="mock", provider_config={"max_tokens": 100})
    )
    await agent.call("hello")

    # The observer could not write, and its captured view is not retroactively
    # changed by the mutator that ran after it...
    observed_settings = dict(observed[0])  # type: ignore[arg-type]
    assert observed_settings == {"system_prompt": None, "max_tokens": 100}
    # ...while the provider DID receive the mutator's change.
    assert provider.calls[0]["kwargs"] == {"max_tokens": 100, "temperature": 0.1}


async def test_before_provider_call_can_add_overwrite_and_delete_settings():
    def hook(*, settings: dict[str, object], **kwargs: object) -> None:
        settings["top_p"] = 0.9  # add
        settings["temperature"] = 0.1  # overwrite
        del settings["max_tokens"]  # delete

    register_hook(BEFORE_PROVIDER_CALL, hook)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("openai", provider)
    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="openai",
            provider_config={"temperature": 0.5, "max_tokens": 100},
        )
    )
    await agent.call("hello")

    assert provider.calls[0]["kwargs"] == {"temperature": 0.1, "top_p": 0.9}


async def test_before_provider_call_can_replace_model():
    def hook(*, model: str, settings: dict[str, object], **kwargs: object) -> None:
        assert model == "original-model"
        # `model` is an immutable str, so it is replaced through `settings`.
        settings["model"] = "fallback-model"

    register_hook(BEFORE_PROVIDER_CALL, hook)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="original-model", provider="mock"))
    await agent.call("hello")

    assert provider.calls[0]["model"] == "fallback-model"


async def test_before_provider_call_can_filter_tools_in_place():
    @register_tool("keep")
    def keep() -> str:
        return "kept"

    @register_tool("drop")
    def drop() -> str:
        return "dropped"

    def hook(*, tools: list[Any], **kwargs: object) -> None:
        tools[:] = [t for t in tools if t.name != "drop"]

    register_hook(BEFORE_PROVIDER_CALL, hook)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["keep", "drop"]))
    await agent.call("hello")

    assert [t.name for t in provider.calls[0]["tools"]] == ["keep"]


async def test_before_provider_call_can_edit_messages_in_place():
    def hook(*, messages: list[Message], **kwargs: object) -> None:
        messages.append(Message(role="user", content="injected by hook"))

    register_hook(BEFORE_PROVIDER_CALL, hook)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("hello")

    sent = provider.calls[0]["messages"]
    assert [m.role for m in sent] == ["system", "user", "user"]
    assert sent[-1].content == "injected by hook"


async def test_provider_settings_hooks_fire_once_per_iteration_before_provider():
    order: list[str] = []

    register_hook(ON_PROVIDER_SETTINGS, lambda **kw: order.append("on_provider_settings"))
    register_hook(BEFORE_PROVIDER_CALL, lambda **kw: order.append("before_provider_call"))
    register_hook(BEFORE_LLM_CALL, lambda **kw: order.append("before_llm_call"))
    register_hook(AFTER_LLM_CALL, lambda **kw: order.append("after_llm_call"))

    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}])
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["echo"]))
    await agent.call("hello")

    # Per iteration: BEFORE_LLM_CALL, then ON_PROVIDER_SETTINGS, then
    # BEFORE_PROVIDER_CALL, then the provider call (AFTER_LLM_CALL).
    assert order == [
        "before_llm_call",
        "on_provider_settings",
        "before_provider_call",
        "after_llm_call",
        "before_llm_call",
        "on_provider_settings",
        "before_provider_call",
        "after_llm_call",
    ]
    assert len(provider.calls) == 2


class _TransientError(Exception):
    def __init__(self) -> None:
        super().__init__("transient")
        self.status_code = 503


async def test_before_provider_call_mutation_survives_error_rule_retry():
    """The retry path reuses the already-mutated objects and does not re-fire."""
    fired: list[int] = []

    def hook(*, settings: dict[str, object], **kwargs: object) -> None:
        fired.append(1)
        settings["temperature"] = 0.7

    register_hook(BEFORE_PROVIDER_CALL, hook)

    inner = MockProvider()
    inner.queue(_terminate_response("done"))

    calls: list[dict[str, Any]] = []

    class FlakyProvider:
        def __init__(self) -> None:
            self._fail_once = True
            self.error_handling = [
                ErrorRule(status_code=503, reaction="retry", message="retrying", retry_after=0)
            ]

        async def create(
            self,
            messages: list[Any],
            *,
            model: str,
            tools: list[Any] | None = None,
            system_prompt: str | None = None,
            **kwargs: Any,
        ) -> Any:
            calls.append({"model": model, "kwargs": dict(kwargs)})
            if self._fail_once:
                self._fail_once = False
                raise _TransientError()
            return await inner.create(
                messages, model=model, tools=tools, system_prompt=system_prompt, **kwargs
            )

        def format_assistant_message(self, response: Any) -> Any:
            return inner.format_assistant_message(response)

        def format_tool_result(self, tool_call: Any, result: Any) -> Any:
            return inner.format_tool_result(tool_call, result)

    register_provider("mock", FlakyProvider())
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call("hello")

    assert response.content == "done"
    # The hook fired exactly once although the provider was called twice.
    assert fired == [1]
    assert len(calls) == 2
    # Both the failed attempt and the retry carried the mutated setting.
    assert calls[0]["kwargs"]["temperature"] == 0.7
    assert calls[1]["kwargs"]["temperature"] == 0.7


@pytest.mark.parametrize("event", [ON_PROVIDER_SETTINGS, BEFORE_PROVIDER_CALL])
async def test_provider_settings_hook_exception_propagates(event: str):
    def bad_hook(**kwargs: object) -> None:
        raise ValueError("hook exploded")

    register_hook(event, bad_hook)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))

    with pytest.raises(ValueError, match="hook exploded"):
        await agent.call("hello")
    # The provider was never reached.
    assert provider.calls == []


async def test_on_count_tokens_fires_once_per_iteration_with_live_objects():
    """ON_COUNT_TOKENS fires after BEFORE_PROVIDER_CALL, before the provider
    call, once per iteration, handing the hook the LIVE objects."""
    order: list[str] = []
    seen: list[dict[str, Any]] = []

    register_hook(BEFORE_PROVIDER_CALL, lambda **kw: order.append("before_provider_call"))
    register_hook(AFTER_LLM_CALL, lambda **kw: order.append("after_llm_call"))

    def hook(*, provider, messages, model, tools, settings, **_kw) -> None:
        order.append("on_count_tokens")
        seen.append(
            {
                "provider": provider,
                "messages": messages,  # the live list, kept for the identity check
                "roles_at_fire_time": [
                    m.role for m in messages
                ],  # snapshot: the loop appends later
                "model": model,
                "tools": tools,
                "settings": settings,
            }
        )
        # Acts only by mutating what it was handed (trigger() discards returns).
        # Liveness proof for `messages`: append a marker the provider must receive.
        messages.append(Message(role="user", content="marker-from-count-hook"))
        settings["temperature"] = 0.25

    register_hook(ON_COUNT_TOKENS, hook)

    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}])
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["echo"]))
    await agent.call("hello")

    # Ordering: after before_provider_call, before the provider call (after_llm_call).
    assert order == [
        "before_provider_call",
        "on_count_tokens",
        "after_llm_call",
        "before_provider_call",
        "on_count_tokens",
        "after_llm_call",
    ]
    assert len(provider.calls) == 2
    assert len(seen) == 2

    first = seen[0]
    assert first["provider"] is provider
    assert first["model"] == "m"
    assert [t.name for t in first["tools"]] == ["echo"]
    # `messages` is the live list: the marker appended in the hook reached the provider.
    assert first["roles_at_fire_time"] == ["system", "user"]  # what the hook saw when it fired
    assert [m.role for m in provider.calls[0]["messages"]] == ["system", "user", "user"]
    assert provider.calls[0]["messages"][-1].content == "marker-from-count-hook"
    # `settings` is the live dict: the mutation reached the provider.
    assert provider.calls[0]["kwargs"]["temperature"] == 0.25
    assert provider.calls[1]["kwargs"]["temperature"] == 0.25
    # Second iteration saw the transcript with the assistant + tool result appended.
    # (The marker stays in the live transcript, so iteration 2 sees it too.)
    assert seen[1]["roles_at_fire_time"] == ["system", "user", "user", "assistant", "tool"]


async def test_on_count_tokens_hook_can_await_provider_count_tokens():
    """A hook may call `await provider.count_tokens(...)` on any message list
    (the live one, or a copy with a hypothetical next turn) and get the
    provider's number back."""
    counted: list[dict[str, Any]] = []

    class CountingProvider(MockProvider):
        async def count_tokens(self, messages, *, model, tools=None, system_prompt=None, **kwargs):
            counted.append(
                {"messages": list(messages), "model": model, "n_tools": len(tools or [])}
            )
            return 1234

    provider = CountingProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    async def hook(*, provider, messages, model, tools, **_kw) -> None:
        count_fn = getattr(provider, "count_tokens", None)
        assert count_fn is not None  # optional method, discovered with getattr
        live = await count_fn(messages, model=model, tools=tools)
        # A hypothetical next turn: pass a copy with one more message appended.
        hypothetical = await count_fn(
            [*messages, Message(role="user", content="and what about this?")],
            model=model,
            tools=tools,
        )
        counted[-1]["results"] = [live, hypothetical]

    register_hook(ON_COUNT_TOKENS, hook)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("hello")

    assert counted[0]["model"] == "m"
    assert [m.role for m in counted[0]["messages"]] == ["system", "user"]
    assert len(counted[1]["messages"]) == 3  # the hypothetical turn was counted
    assert counted[-1]["results"] == [1234, 1234]


async def test_on_count_tokens_noop_hook_makes_no_counting_request():
    """coreouto never counts on its own: a hook that does nothing must not
    trigger any counting request."""
    counting_calls: list[dict[str, Any]] = []

    class GuardedProvider(MockProvider):
        async def count_tokens(self, *args: Any, **kwargs: Any) -> int:
            counting_calls.append({"args": args, "kwargs": kwargs})
            raise AssertionError("count_tokens must not be called unless a hook asks")

    provider = GuardedProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    register_hook(ON_COUNT_TOKENS, lambda **kw: None)  # registered, but does nothing
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call("hello")

    assert response.content == "done"
    assert counting_calls == []
    assert len(provider.calls) == 1


async def test_on_count_tokens_hook_exception_propagates_and_provider_is_never_called():
    def bad_hook(**kwargs: object) -> None:
        raise ValueError("count hook exploded")

    register_hook(ON_COUNT_TOKENS, bad_hook)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))

    with pytest.raises(ValueError, match="count hook exploded"):
        await agent.call("hello")
    # The provider was never reached.
    assert provider.calls == []


async def test_on_count_tokens_does_not_refire_on_error_rule_retry():
    """Like the other per-iteration events: once per iteration, not per retry."""
    fired: list[int] = []

    def hook(**kwargs: object) -> None:
        fired.append(1)

    register_hook(ON_COUNT_TOKENS, hook)

    inner = MockProvider()
    inner.queue(_terminate_response("done"))

    create_calls: list[int] = []

    class FlakyProvider:
        def __init__(self) -> None:
            self._fail_once = True
            self.error_handling = [
                ErrorRule(status_code=503, reaction="retry", message="retrying", retry_after=0)
            ]

        async def create(
            self,
            messages: list[Any],
            *,
            model: str,
            tools: list[Any] | None = None,
            system_prompt: str | None = None,
            **kwargs: Any,
        ) -> Any:
            create_calls.append(1)
            if self._fail_once:
                self._fail_once = False
                raise _TransientError()
            return await inner.create(
                messages, model=model, tools=tools, system_prompt=system_prompt, **kwargs
            )

        def format_assistant_message(self, response: Any) -> Any:
            return inner.format_assistant_message(response)

        def format_tool_result(self, tool_call: Any, result: Any) -> Any:
            return inner.format_tool_result(tool_call, result)

    register_provider("mock", FlakyProvider())
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call("hello")

    assert response.content == "done"
    # The provider was called twice (failure + retry); the event fired once.
    assert len(create_calls) == 2
    assert fired == [1]


@pytest.mark.parametrize("key", ["model", "tools", "messages"])
async def test_provider_passthrough_reserved_call_keys_raise_before_any_call(key: str):
    """`provider_passthrough` cannot pre-set the call arguments the loop owns.

    Before the settings hooks existed this crashed with `TypeError: got
    multiple values for keyword argument`; the hooks must not turn that loud
    failure into a silent override. The guard runs before either hook fires.
    """
    fired: list[str] = []
    register_hook(ON_PROVIDER_SETTINGS, lambda **kw: fired.append("on_provider_settings"))
    register_hook(BEFORE_PROVIDER_CALL, lambda **kw: fired.append("before_provider_call"))
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(
        AgentConfig(name="test", model="m", provider="mock", provider_passthrough={key: "override"})
    )

    with pytest.raises(ValueError, match=key) as exc_info:
        await agent.call("hello")

    assert "BEFORE_PROVIDER_CALL" in str(exc_info.value)
    assert provider.calls == []
    assert fired == []


async def test_provider_passthrough_system_prompt_is_still_allowed():
    """`system_prompt` is not a reserved call key: it worked before the hooks
    existed and must keep working."""
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(
        AgentConfig(
            name="test", model="m", provider="mock", provider_passthrough={"system_prompt": "SP"}
        )
    )
    await agent.call("hello")

    assert provider.calls[0]["system_prompt"] == "SP"


async def test_before_provider_call_settings_override_call_arguments():
    """`settings["messages"]`, `settings["tools"]` and `settings["system_prompt"]`
    written by a hook reach the provider.

    This pins the precedence `_resolve_provider_settings` promises: the call
    arguments are defaults and a hook's `settings` entry wins over them. The
    guard against reserved keys only inspects the pre-hook merge, so a hook's
    own writes are never rejected.
    """
    replacement_messages = [Message(role="user", content="replacement transcript")]

    @register_tool("keep")
    def keep() -> str:
        return "kept"

    def hook(*, settings: dict[str, object], **kwargs: object) -> None:
        settings["messages"] = replacement_messages
        settings["tools"] = []
        settings["system_prompt"] = "hook system prompt"

    register_hook(BEFORE_PROVIDER_CALL, hook)
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["keep"]))
    await agent.call("hello")

    assert provider.calls[0]["messages"] == replacement_messages
    assert provider.calls[0]["tools"] == []
    assert provider.calls[0]["system_prompt"] == "hook system prompt"


async def test_on_provider_settings_cannot_change_messages_or_tools():
    """The observer's `messages` and `tools` are copies: appending to or
    clearing them changes nothing the provider receives.

    The copies are shallow by design: the entries are the same objects the
    loop uses, which the observer records to pin the documented contract."""
    seen: list[list[str]] = []
    entries: list[list[object]] = []

    def observer(*, messages: list[Message], tools: list[Any], **kwargs: object) -> None:
        seen.append([m.role for m in messages])
        entries.append([*messages, *tools])
        messages.append(Message(role="user", content="appended by observer"))
        tools.clear()

    register_hook(ON_PROVIDER_SETTINGS, observer)

    @register_tool("keep")
    def keep() -> str:
        return "kept"

    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)
    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["keep"]))
    await agent.call("hello")

    assert seen == [["system", "user"]]
    sent = provider.calls[0]
    assert [m.role for m in sent["messages"]] == ["system", "user"]
    assert sent["messages"][0].content == _DEFAULT_SYSTEM_PROMPT
    assert [t.name for t in sent["tools"]] == ["keep"]
    # Shallow copy: the entries the observer saw ARE the live objects the loop
    # and the provider use (a deep copy is deliberately not made), so an
    # observer must not mutate them.
    assert all(a is b for a, b in zip(entries[0][:2], sent["messages"], strict=True))
    assert entries[0][2] is sent["tools"][0]


class _StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


async def test_provider_settings_hooks_fire_once_per_iteration_across_error_reactions():
    """The `user_message` and `tool_result` reactions `continue` the loop, which
    starts a new iteration: each hook fires exactly once per iteration — never
    twice for the same one, and never skipped for a retried one."""
    order: list[str] = []
    register_hook(ON_PROVIDER_SETTINGS, lambda **kw: order.append("on_provider_settings"))
    register_hook(BEFORE_PROVIDER_CALL, lambda **kw: order.append("before_provider_call"))
    register_hook(ON_PROVIDER_ERROR, lambda **kw: order.append(f"error:{kw['reaction']}"))

    @register_tool("search")
    def search(q: str) -> str:
        return f"results for {q}"

    inner = MockProvider()
    inner.queue(
        MockLLMResponse(tool_calls=[{"id": "tc1", "name": "search", "arguments": {"q": "x"}}]),
        _terminate_response("done"),
    )

    class ReactionProvider:
        """Raise the queued errors in order (429 -> `user_message`, 400 ->
        `tool_result`), then succeed."""

        def __init__(self) -> None:
            self.error_handling = [
                ErrorRule(status_code=429, reaction="user_message", message="rate limited"),
                ErrorRule(status_code=400, reaction="tool_result", message="tool rejected"),
            ]
            self._raise: list[Exception] = [_StatusError(429), _StatusError(400)]

        async def create(
            self,
            messages: list[Any],
            *,
            model: str,
            tools: list[Any] | None = None,
            system_prompt: str | None = None,
            **kwargs: Any,
        ) -> Any:
            if self._raise:
                raise self._raise.pop(0)
            return await inner.create(
                messages, model=model, tools=tools, system_prompt=system_prompt, **kwargs
            )

        def format_assistant_message(self, response: Any) -> Any:
            return inner.format_assistant_message(response)

        def format_tool_result(self, tool_call: Any, result: Any) -> Any:
            return inner.format_tool_result(tool_call, result)

    register_provider("mock", ReactionProvider())
    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["search"]))
    response = await agent.call("hello")

    assert response.content == "done"
    assert len(inner.calls) == 2  # the tool-call turn and the final turn
    # Both reactions ran (not retried): iteration 3 started from the transcript
    # the `user_message` reaction produced — no assistant/tool message exists
    # yet at iteration 2, so the `tool_result` rule appended nothing (see
    # ErrorRule) and the loop simply continued with a fresh settings pass.
    assert [m.role for m in inner.calls[0]["messages"]] == ["system", "user", "user"]
    assert [m.role for m in response.messages][-2:] == ["tool", "assistant"]
    assert order == [
        # Iteration 1: 429 -> a user message is queued, loop continues.
        "on_provider_settings",
        "before_provider_call",
        "error:user_message",
        # Iteration 2: 400 -> `tool_result` reaction, loop continues.
        "on_provider_settings",
        "before_provider_call",
        "error:tool_result",
        # Iteration 3: the model calls the tool.
        "on_provider_settings",
        "before_provider_call",
        # Iteration 4: the model answers.
        "on_provider_settings",
        "before_provider_call",
    ]


async def test_override_at_call_time():
    @register_tool("think")
    def think() -> str:
        return "thought"

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "think", "arguments": {}}]))
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "think", "arguments": {}}]))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", max_iterations=5))
    with pytest.raises(
        MaxIterationsError,
        match=r"max_iterations \(2\) reached without terminating the loop",
    ):
        await agent.call(
            "hello",
            override=AgentConfig(
                name="ovr", model="m", provider="mock", max_iterations=2, tools=["think"]
            ),
        )


async def test_tool_error_surfaces_as_is_error():
    @register_tool("boom")
    def boom() -> str:
        raise RuntimeError("exploded")

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "tc1", "name": "boom", "arguments": {}}]))
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["boom"]))
    await agent.call("hello")

    _tc, result = provider.formatted_tool_results[0]
    assert isinstance(result, ToolResult)
    assert result.is_error is True
    assert "RuntimeError: exploded" in result.content


async def test_missing_tool_raises_keyerror():
    register_provider("mock", MockProvider())
    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["nonexistent"]))
    with pytest.raises(KeyError, match=r"tool not registered: 'nonexistent'"):
        await agent.call("hello")


async def test_missing_provider_raises_keyerror():
    agent = Agent(AgentConfig(name="test", model="m", provider="nonexistent"))
    with pytest.raises(KeyError, match="provider not registered"):
        await agent.call("hello")


async def test_async_tool_handler():
    @register_tool("async_echo")
    async def async_echo(msg: str) -> str:
        return f"async-{msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "async_echo", "arguments": {"msg": "hi"}}]
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["async_echo"]))
    await agent.call("hello")

    _tc, result = provider.formatted_tool_results[0]
    assert result.content == "async-hi"


async def test_usage_tracking():
    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            content="done",
            prompt_tokens=10,
            completion_tokens=5,
        )
    )
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call("hello")

    assert len(response.usage) == 1
    assert response.usage[0].prompt_tokens == 10
    assert response.usage[0].completion_tokens == 5
    assert response.usage[0].total_tokens == 15


async def test_usage_tracking_multiple_iterations():
    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "noop", "arguments": {}}],
            prompt_tokens=5,
            completion_tokens=3,
        )
    )
    provider.queue(
        MockLLMResponse(
            content="done",
            prompt_tokens=8,
            completion_tokens=4,
        )
    )
    register_provider("mock", provider)

    @register_tool("noop")
    def noop() -> str:
        return "ok"

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["noop"]))
    response = await agent.call("hello")

    assert len(response.usage) == 2
    assert response.usage[0].prompt_tokens == 5
    assert response.usage[0].completion_tokens == 3
    assert response.usage[1].prompt_tokens == 8
    assert response.usage[1].completion_tokens == 4


async def test_agent_store_config_and_provider_name():
    cfg = AgentConfig(name="test", model="m", provider="mock")
    agent = Agent(cfg)
    assert agent.config is cfg
    assert agent.provider_name == "mock"


async def test_max_iterations_zero():
    @register_tool("think")
    def think() -> str:
        return "thought"

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "think", "arguments": {}}]))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(name="test", model="m", provider="mock", max_iterations=0, tools=["think"])
    )
    with pytest.raises(
        MaxIterationsError,
        match=r"max_iterations \(0\) reached without terminating the loop",
    ):
        await agent.call("hello")


async def test_provider_config_forwarded_to_provider():
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="mock",
            provider_config={"temperature": 0.5, "max_tokens": 100},
        )
    )
    await agent.call("hello")

    assert provider.calls[0]["kwargs"] == {"temperature": 0.5, "max_tokens": 100}


async def test_max_iterations_raises_when_loop_never_terminates():
    @register_tool("think")
    def think() -> str:
        return "thought"

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "think", "arguments": {}}]))
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "think", "arguments": {}}]))
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "think", "arguments": {}}]))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(name="test", model="m", provider="mock", max_iterations=2, tools=["think"])
    )
    with pytest.raises(
        MaxIterationsError,
        match=r"max_iterations \(2\) reached without terminating the loop",
    ):
        await agent.call("hello")


async def test_max_tokens_translates_per_provider():
    for pname, expected_key in (
        ("openai", "max_tokens"),
        ("openai-response", "max_output_tokens"),
        ("anthropic", "max_tokens"),
        ("google", "max_output_tokens"),
    ):
        provider = MockProvider()
        provider.queue(_terminate_response("done"))
        register_provider(pname, provider)

        agent = Agent(
            AgentConfig(
                name="test",
                model="m",
                provider=pname,
                provider_config={"max_tokens": 100},
            )
        )
        await agent.call("hello")

        assert provider.calls[0]["kwargs"] == {expected_key: 100}
        clear_providers()


async def test_reasoning_effort_forwards_per_provider():
    cases = [
        (
            "openai-response",
            {"reasoning_effort": "medium"},
            {"reasoning": {"effort": "medium"}},
        ),
        (
            "anthropic",
            {"reasoning_effort": "high"},
            {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
            },
        ),
    ]
    for pname, provider_config, expected_kwargs in cases:
        provider = MockProvider()
        provider.queue(_terminate_response("done"))
        register_provider(pname, provider)

        agent = Agent(
            AgentConfig(
                name="test",
                model="m",
                provider=pname,
                provider_config=provider_config,
            )
        )
        await agent.call("hello")

        assert provider.calls[0]["kwargs"] == expected_kwargs, pname
        clear_providers()


async def test_reasoning_effort_anthropic_none_drops_kwarg():
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("anthropic", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="anthropic",
            provider_config={"reasoning_effort": "none"},
        )
    )
    await agent.call("hello")

    assert provider.calls[0]["kwargs"] == {}


async def test_provider_passthrough_merges_with_normalized():
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("openai", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="openai",
            provider_config={"temperature": 0.5},
            provider_passthrough={"top_logprobs": 5},
        )
    )
    await agent.call("hello")

    assert provider.calls[0]["kwargs"] == {"temperature": 0.5, "top_logprobs": 5}


async def test_provider_passthrough_overrides_normalized_on_conflict():
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("openai", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="openai",
            provider_config={"max_tokens": 100},
            provider_passthrough={"max_output_tokens": 200},
        )
    )
    await agent.call("hello")

    assert provider.calls[0]["kwargs"] == {"max_tokens": 100, "max_output_tokens": 200}


async def test_unknown_provider_config_key_raises():
    register_provider("openai", MockProvider())
    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="openai",
            provider_config={"response_format": {"type": "json_object"}},
        )
    )
    with pytest.raises(ValueError, match=r"unknown provider_config key 'response_format'"):
        await agent.call("hello")


async def test_text_only_response_terminates_loop():
    """A response with only text (no tool call) terminates the loop. The text
    becomes the final answer. No `finish` tool call needed.
    """
    provider = MockProvider()
    provider.queue(_terminate_response("just text"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", max_iterations=2))
    response = await agent.call("hello")

    assert response.content == "just text"
    assert response.iterations == 1
    assert response.stop_reason == "finish"


async def test_empty_response_continues_loop_until_content():
    """An empty response (no content, no tool calls) does NOT terminate the
    loop — the model is treated as still working (e.g. a thinking-only turn).
    The loop re-prompts until the model produces content with no tool calls.
    """
    provider = MockProvider()
    provider.queue(MockLLMResponse(content=""), _terminate_response("real answer"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", max_iterations=5))
    response = await agent.call("hello")

    assert response.content == "real answer"
    assert response.iterations == 2
    assert response.stop_reason == "finish"


async def test_history_prepended_to_messages():
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    history = [
        Message(role="user", content="earlier question"),
        Message(role="assistant", content="earlier answer"),
    ]
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("new question", history=history)

    messages = provider.calls[0]["messages"]
    assert len(messages) == 4
    assert messages[0].role == "system"
    assert messages[1].role == "user"
    assert messages[1].content == "earlier question"
    assert messages[2].role == "assistant"
    assert messages[2].content == "earlier answer"
    assert messages[3].role == "user"
    assert messages[3].content == "new question"


async def test_history_none_default_preserves_existing_behavior():
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("hello")

    messages = provider.calls[0]["messages"]
    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[1].role == "user"
    assert messages[1].content == "hello"


async def test_history_empty_list_equals_none():
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("hello", history=[])

    messages = provider.calls[0]["messages"]
    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[1].content == "hello"


async def test_history_with_system_prompt_prepends_cfg_first():
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    history = [
        Message(role="user", content="earlier"),
        Message(role="assistant", content="answer"),
    ]
    agent = Agent(AgentConfig(name="test", model="m", provider="mock", system_prompt="you are X"))
    await agent.call("new", history=history)

    messages = provider.calls[0]["messages"]
    assert len(messages) == 4
    assert messages[0].role == "system"
    assert messages[0].content == "you are X"
    assert messages[1].role == "user"
    assert messages[1].content == "earlier"
    assert messages[2].role == "assistant"
    assert messages[2].content == "answer"
    assert messages[3].role == "user"
    assert messages[3].content == "new"


async def test_history_can_be_fabricated():
    provider = MockProvider()
    captured_messages: list = []

    original_create = provider.create

    async def capturing_create(messages, **kwargs):
        captured_messages.append(list(messages))
        return await original_create(messages, **kwargs)

    provider.create = capturing_create
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    fake_history = [
        Message(role="user", content="fabricated question 1"),
        Message(role="assistant", content="fabricated answer 1"),
        Message(role="user", content="fabricated question 2"),
        Message(role="assistant", content="fabricated answer 2"),
    ]
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("real question", history=fake_history)

    sent = captured_messages[0]
    assert sent[0].role == "system"
    non_system = [m for m in sent if m.role != "system"]
    assert [m.content for m in non_system] == [
        "fabricated question 1",
        "fabricated answer 1",
        "fabricated question 2",
        "fabricated answer 2",
        "real question",
    ]


async def test_history_preserves_assistant_tool_calls():
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    history = [
        Message(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(id="hist_tc1", name="search", arguments={"q": "x"}),
            ],
        ),
        Message(role="tool", content="search result", tool_call_id="hist_tc1", name="search"),
    ]
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("continue", history=history)

    messages = provider.calls[0]["messages"]
    assert messages[0].role == "system"
    assert messages[1].role == "assistant"
    assert messages[1].tool_calls is not None
    assert messages[1].tool_calls[0].name == "search"
    assert messages[2].role == "tool"
    assert messages[2].tool_call_id == "hist_tc1"


def test_call_sync_passes_history_through():
    from coreouto.sync import call_sync

    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    history = [Message(role="user", content="prev"), Message(role="assistant", content="ans")]
    response = call_sync(agent, "new", history=history)
    assert response.content == "ok"
    sent = provider.calls[0]["messages"]
    assert [m.content for m in sent] == [_DEFAULT_SYSTEM_PROMPT, "prev", "ans", "new"]


async def test_history_works_with_override():
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", system_prompt="default"))
    history = [Message(role="user", content="q1"), Message(role="assistant", content="a1")]
    override = AgentConfig(
        name="ovr",
        model="m",
        provider="mock",
        system_prompt="override prompt",
    )
    await agent.call("q2", history=history, override=override)

    messages = provider.calls[0]["messages"]
    assert messages[0].role == "system"
    assert messages[0].content == "override prompt"
    assert messages[1].content == "q1"
    assert messages[2].content == "a1"
    assert messages[3].content == "q2"


async def test_inject_user_message_basic():
    @register_tool("noop")
    def noop() -> str:
        return "ok"

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t1", "name": "noop", "arguments": {}}]))
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["noop"]))
    agent.inject_user_message("injected mid-loop")
    response = await agent.call("initial")

    sent = provider.calls[1]["messages"]
    contents = [m.content for m in sent if m.role == "user"]
    assert "initial" in contents
    assert "injected mid-loop" in contents
    assert response.content == "ok"


async def test_inject_user_message_fires_hook():
    @register_tool("noop")
    def noop() -> str:
        return "ok"

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t1", "name": "noop", "arguments": {}}]))
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    injection_events: list[Message] = []

    def capture(message, **_):
        injection_events.append(message)

    register_hook("on_user_injection", capture)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["noop"]))
    agent.inject_user_message("hi from outside")
    await agent.call("hi from caller")

    assert len(injection_events) == 1
    assert injection_events[0].role == "user"
    assert injection_events[0].content == "hi from outside"


async def test_inject_multiple_messages_all_drained_in_one_iteration():
    @register_tool("noop")
    def noop() -> str:
        return "ok"

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t1", "name": "noop", "arguments": {}}]))
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["noop"]))
    agent.inject_user_message("first")
    agent.inject_user_message("second")
    agent.inject_user_message("third")
    await agent.call("initial")

    sent = provider.calls[1]["messages"]
    user_contents = [m.content for m in sent if m.role == "user"]
    for expected in ["initial", "first", "second", "third"]:
        assert expected in user_contents, f"missing {expected!r} in {user_contents}"


async def test_inject_from_concurrent_task():
    import asyncio

    @register_tool("noop")
    def noop() -> str:
        return "ok"

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t1", "name": "noop", "arguments": {}}]))
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", tools=["noop"]))

    async def inject_after_delay():
        await asyncio.sleep(0)
        agent.inject_user_message("from another task")

    task = asyncio.create_task(inject_after_delay())
    _ = task
    response = await agent.call("initial")

    sent = provider.calls[1]["messages"]
    user_contents = [m.content for m in sent if m.role == "user"]
    for expected in ["initial", "from another task"]:
        assert expected in user_contents, f"missing {expected!r} in {user_contents}"
    assert response.content == "ok"


async def test_no_injection_no_change():
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("only message")

    sent = provider.calls[0]["messages"]
    assert len(sent) == 2
    assert sent[0].role == "system"
    assert sent[1].content == "only message"


async def test_on_finish_hook_receives_extracted_content():
    received = []

    def hook(**kwargs):
        received.append(kwargs)

    register_hook(ON_FINISH, hook)

    provider = MockProvider()
    provider.queue(_terminate_response("my answer"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call("hello")

    assert response.content == "my answer"
    assert len(received) == 1
    assert received[0]["content"] == "my answer"
    assert received[0]["iterations"] == 1
    assert "messages" in received[0]
    assert "tool_call_id" not in received[0]


async def test_tool_returning_list_of_content_blocks():
    @register_tool("show_image")
    async def show_image(label: str) -> list:
        return [
            TextBlock(text=f"Image for: {label}"),
            ImageBlock(data=b"\x89PNG\r\nfake-bytes", mime_type="image/png"),
        ]

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "show_image", "arguments": {"label": "cat"}}]
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call("show me a cat")

    assert response.content == "done"
    assert len(provider.calls) == 2
    second_call_messages = provider.calls[1]["messages"]
    tool_msg = next(m for m in second_call_messages if m.role == "tool")
    assert tool_msg.tool_call_id == "tc1"
    assert isinstance(tool_msg.content, list)
    assert len(tool_msg.content) == 2
    assert isinstance(tool_msg.content[0], TextBlock)
    assert tool_msg.content[0].text == "Image for: cat"
    assert isinstance(tool_msg.content[1], ImageBlock)
    assert tool_msg.content[1].data == b"\x89PNG\r\nfake-bytes"
    assert tool_msg.content[1].mime_type == "image/png"


async def test_tool_returning_tool_result_with_blocks():
    @register_tool("fetch")
    async def fetch(q: str) -> ToolResult:
        return ToolResult(
            tool_call_id="",
            blocks=[ImageBlock(data=b"jpeg-bytes", mime_type="image/jpeg")],
        )

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(tool_calls=[{"id": "tc1", "name": "fetch", "arguments": {"q": "x"}}])
    )
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("fetch")

    tool_msg = next(m for m in provider.calls[1]["messages"] if m.role == "tool")
    assert isinstance(tool_msg.content, list)
    assert tool_msg.content[0].data == b"jpeg-bytes"


async def test_tool_returning_plain_string_still_works():
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"got: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}])
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("test")

    tool_msg = next(m for m in provider.calls[1]["messages"] if m.role == "tool")
    assert tool_msg.content == "got: hi"


async def test_parallel_tool_calls_run_concurrently():
    """When parallel_tool_calls=True, two tool calls dispatched in the
    same LLM turn should run concurrently via asyncio.gather. We measure
    overlap with a shared barrier.
    """
    import time

    barrier = asyncio.Event()
    start: list[float] = []
    end: list[float] = []

    @register_tool("slow")
    async def slow() -> str:
        start.append(time.perf_counter())
        await barrier.wait()
        end.append(time.perf_counter())
        return "slow"

    @register_tool("fast")
    async def fast() -> str:
        start.append(time.perf_counter())
        barrier.set()
        end.append(time.perf_counter())
        return "fast"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[
                {"id": "tc_slow", "name": "slow", "arguments": {}},
                {"id": "tc_fast", "name": "fast", "arguments": {}},
            ]
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="mock",
            tools=["slow", "fast"],
            parallel_tool_calls=True,
        )
    )
    await agent.call("go")

    assert len(start) == 2
    assert len(end) == 2
    # If parallel: both tools started before either ended. If sequential:
    # slow starts, then ends, then fast starts. We assert both started
    # before slow ended.
    assert end[0] - start[0] < 0.01 or end[1] - start[1] < 0.01, (
        "tools ran sequentially (no concurrency overlap)"
    )


async def test_sync_tools_dont_block_event_loop_when_parallel():
    """Two long-running sync tools should run in parallel via the thread
    pool. If they ran serially on the event loop, total time would be
    ~2x one tool's sleep. With to_thread offload, total time is ~1x.
    """
    import time

    @register_tool("sleep_a")
    def sleep_a() -> str:
        time.sleep(0.2)
        return "a"

    @register_tool("sleep_b")
    def sleep_b() -> str:
        time.sleep(0.2)
        return "b"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[
                {"id": "tc_a", "name": "sleep_a", "arguments": {}},
                {"id": "tc_b", "name": "sleep_b", "arguments": {}},
            ]
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="mock",
            tools=["sleep_a", "sleep_b"],
            parallel_tool_calls=True,
        )
    )
    t0 = time.perf_counter()
    await agent.call("go")
    elapsed = time.perf_counter() - t0

    # Serial: ~0.4s. Parallel via to_thread: ~0.2s. Allow generous bound.
    assert elapsed < 0.35, f"sync tools ran serially: {elapsed:.3f}s"


async def test_non_parallelizable_tool_forces_serial_dispatch():
    """A single non-parallelizable tool in a turn forces the whole turn
    to run serially, even when parallel_tool_calls=True.
    """

    @register_tool("parallel_ok")
    async def parallel_ok() -> str:
        return "ok"

    @register_tool("must_be_alone", parallelizable=False)
    async def must_be_alone() -> str:
        return "alone"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[
                {"id": "tc1", "name": "parallel_ok", "arguments": {}},
                {"id": "tc2", "name": "must_be_alone", "arguments": {}},
            ]
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="mock",
            tools=["parallel_ok", "must_be_alone"],
            parallel_tool_calls=True,
        )
    )
    response = await agent.call("go")

    # Both tools still ran (in serial order), and the loop terminated.
    assert response.content == "done"


async def test_parallel_tool_results_in_history_preserve_order():
    """When two tools run in parallel, their tool result messages in the
    conversation history should be in the same order as the model's
    tool_calls (not whatever order asyncio.gather happened to finish).
    """

    invocations: list[str] = []

    @register_tool("a")
    async def a() -> str:
        invocations.append("a-start")
        await asyncio.sleep(0.05)
        invocations.append("a-end")
        return "a-result"

    @register_tool("b")
    async def b() -> str:
        invocations.append("b-start")
        await asyncio.sleep(0.0)
        invocations.append("b-end")
        return "b-result"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[
                {"id": "tc_a", "name": "a", "arguments": {}},
                {"id": "tc_b", "name": "b", "arguments": {}},
            ]
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="mock",
            tools=["a", "b"],
            parallel_tool_calls=True,
        )
    )
    await agent.call("go")

    # The second LLM call should have tool messages in input order (a, b)
    second_call = provider.calls[1]
    tool_messages = [m for m in second_call["messages"] if m.role == "tool"]
    assert len(tool_messages) == 2
    assert tool_messages[0].content == "a-result"
    assert tool_messages[1].content == "b-result"


async def test_parallel_default_off_preserves_legacy_sequential():
    """Default parallel_tool_calls=False keeps the legacy sequential
    behavior. Two tools run one after the other.
    """
    invocations: list[str] = []

    @register_tool("one")
    async def one() -> str:
        invocations.append("one")
        return "1"

    @register_tool("two")
    async def two() -> str:
        invocations.append("two")
        return "2"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[
                {"id": "tc1", "name": "one", "arguments": {}},
                {"id": "tc2", "name": "two", "arguments": {}},
            ]
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(
            name="test",
            model="m",
            provider="mock",
            tools=["one", "two"],
        )
    )
    await agent.call("go")

    assert invocations == ["one", "two"]


async def test_default_max_iterations_is_unlimited():
    """By default max_iterations is None, which means the loop never
    raises MaxIterationsError on iteration count alone. A text-only
    response terminates the loop normally.
    """
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call("hi")
    assert response.content == "ok"
    assert response.stop_reason == "finish"


async def test_max_iterations_explicit_none_is_unlimited():
    """Setting max_iterations=None explicitly is the same as the default."""
    provider = MockProvider()
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock", max_iterations=None))
    response = await agent.call("hi")
    assert response.content == "ok"
    assert response.stop_reason == "finish"


async def test_max_iterations_finite_still_raises():
    """When max_iterations is a positive int, the loop still raises
    MaxIterationsError after that many iterations when the model keeps
    producing tool calls without terminating.
    """

    @register_tool("noop")
    def noop() -> str:
        return "ok"

    provider = MockProvider()
    for _ in range(5):
        provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "noop", "arguments": {}}]))
    register_provider("mock", provider)

    agent = Agent(
        AgentConfig(name="test", model="m", provider="mock", max_iterations=3, tools=["noop"])
    )
    with pytest.raises(
        MaxIterationsError,
        match=r"max_iterations \(3\) reached without terminating the loop",
    ):
        await agent.call("hi")


async def test_response_stop_reason_default_is_finish():
    provider = MockProvider()
    provider.queue(_terminate_response("done"))
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call("hello")

    assert response.stop_reason == "finish"


# ---------------------------------------------------------------------------
# Provider-driven loop termination
# ---------------------------------------------------------------------------
# The loop ends on a response with no tool_calls, mapping the provider's
# natural end-of-turn signal to Response.stop_reason "finish". Before that,
# unrecoverable provider signals (max_tokens, refusal, content_filter,
# SAFETY, failed, cancelled, ...) end the loop immediately and surface their
# specific literal. Responses that do carry tool_calls continue the loop.


async def test_anthropic_tool_use_stop_reason_continues_loop():
    # A `tool_use` stop_reason with actual tool calls means the model is
    # mid-task. The loop executes the tool and continues, terminating only
    # when the model later returns a text-only response.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="tool_use",
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"
    assert response.stop_reason == "finish"


async def test_anthropic_max_tokens_stop_reason_terminates_and_surfaces_stop_reason():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="partial", stop_reason="max_tokens"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.stop_reason == "max_tokens"


async def test_anthropic_refusal_stop_reason_terminates_and_surfaces_stop_reason():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="I cannot help.", stop_reason="refusal"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic"))
    response = await agent.call("hello")

    assert response.stop_reason == "refusal"


async def test_anthropic_context_window_exceeded_terminates_after_one_provider_call():
    # `model_context_window_exceeded` (Claude 4.5+ when input + max_tokens
    # overflows the context window) is an unrecoverable termination: the
    # prompt itself does not fit, so re-sending it can never succeed. The
    # loop must terminate immediately instead of re-prompting until
    # max_iterations. content is empty, so Response.content falls back to "".
    provider = MockProvider()
    provider.queue(MockLLMResponse(content=None, stop_reason="model_context_window_exceeded"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic", max_iterations=4))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.stop_reason == "context_window_exceeded"
    assert response.content == ""
    assert len(provider.calls) == 1


async def test_anthropic_context_window_exceeded_with_tool_calls_drops_them():
    # The check runs before tool execution, so tool calls on an over-long
    # response are dropped: the handler never runs and no tool message is
    # appended to the transcript.
    side_effect: list[str] = []

    @register_tool("echo")
    def echo(msg: str) -> str:
        side_effect.append(msg)
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            stop_reason="model_context_window_exceeded",
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
        )
    )
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.stop_reason == "context_window_exceeded"
    assert len(provider.calls) == 1
    assert side_effect == []
    assert all(m.role != "tool" for m in response.messages)


async def test_model_context_window_exceeded_is_anthropic_only():
    # The fix is scoped to anthropic: the raw value is not in any other
    # provider's reason set, so on e.g. openai it is an unknown finish_reason
    # and the loop behaves exactly as before (no content + no tool calls
    # re-prompts until max_iterations).
    provider = MockProvider()
    for _ in range(3):
        provider.queue(MockLLMResponse(content=None, stop_reason="model_context_window_exceeded"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai", max_iterations=3))
    with pytest.raises(MaxIterationsError):
        await agent.call("hello")

    assert len(provider.calls) == 3


async def test_openai_chat_tool_calls_finish_reason_continues_loop():
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="tool_calls",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="stop"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_openai_chat_length_finish_reason_terminates_and_surfaces_stop_reason():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="partial", stop_reason="length"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai"))
    response = await agent.call("hello")

    assert response.stop_reason == "length"


async def test_openai_chat_content_filter_finish_reason_terminates_and_surfaces_stop_reason():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="filtered", stop_reason="content_filter"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai"))
    response = await agent.call("hello")

    assert response.stop_reason == "content_filter"


async def test_openai_responses_completed_with_tool_calls_continues_loop():
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="completed",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="completed"))
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_openai_responses_completed_without_tool_calls_terminates():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="done", stop_reason="completed"))
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.stop_reason == "finish"


async def test_openai_responses_incomplete_terminates_and_surfaces_stop_reason():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="partial", stop_reason="incomplete:max_output_tokens"))
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response"))
    response = await agent.call("hello")

    assert response.stop_reason == "incomplete"


async def test_google_stop_finish_reason_with_tool_calls_continues_loop():
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="STOP",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="STOP"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_google_stop_without_tool_calls_terminates():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="done", stop_reason="STOP"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.stop_reason == "finish"


async def test_google_safety_finish_reason_terminates_even_with_tool_calls():
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="SAFETY",
        )
    )
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google", tools=["echo"]))
    response = await agent.call("hello")

    # SAFETY must override any tool_calls — refuse to execute unsafe tool calls.
    assert response.iterations == 1
    assert response.stop_reason == "finish"


async def test_google_max_tokens_finish_reason_terminates_with_max_tokens_literal():
    # Gemini's MAX_TOKENS finish_reason is surfaced on Response.stop_reason
    # as the "max_tokens" literal (mirroring Anthropic) so callers can
    # distinguish a length cap from a clean finish.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="partial", stop_reason="MAX_TOKENS"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google"))
    response = await agent.call("hello")

    assert response.stop_reason == "max_tokens"


async def test_unknown_provider_falls_back_to_no_tool_calls_rule():
    @register_tool("think")
    def think() -> str:
        return "ok"

    provider = MockProvider()
    provider.queue(MockLLMResponse(tool_calls=[{"id": "t", "name": "think", "arguments": {}}]))
    provider.queue(MockLLMResponse(content="done"))
    register_provider("custom", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="custom", tools=["think"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


# ---------------------------------------------------------------------------
# Provider-specific stop_reason handling
# ---------------------------------------------------------------------------
# The loop first checks whether the provider's stop_reason/status is an
# unrecoverable termination; if so, it ends immediately. Otherwise, the
# presence or absence of tool_calls decides: no tool_calls means the model
# is done and the loop terminates. These tests exercise unusual but valid
# stop_reason values alongside the new no-tool-call termination policy.


async def test_anthropic_pause_turn_without_tool_calls_terminates():
    # `pause_turn` is not an unrecoverable stop_reason. When it appears
    # on a text-only response (no tool_calls), the loop terminates cleanly
    # and the response text becomes the final answer.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="mid-turn", stop_reason="pause_turn"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "mid-turn"
    assert response.stop_reason == "finish"


async def test_anthropic_unknown_stop_reason_continues_loop():
    # Any unrecognized stop_reason on Anthropic is treated as CONTINUE
    # rather than risking a silent termination on a future API addition.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="future_anthropic_value",
        )
    )
    provider.queue(MockLLMResponse(content="done"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_anthropic_none_stop_reason_with_tool_calls_continues():
    # A response with no stop_reason at all (e.g. legacy SDK version) and
    # tool calls present must continue the loop.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason=None,
        )
    )
    provider.queue(MockLLMResponse(content="done"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_openai_chat_function_call_legacy_continues_loop():
    # The deprecated `function_call` finish_reason is the singular
    # predecessor of the modern `tool_calls` field — it is a "I called a
    # function" signal, not a finish signal. coreouto treats it the same
    # as `tool_calls`: the loop continues so the function call can be
    # executed. Note that the legacy function_call is a singular
    # field on the message, not a list; a real OpenAI Chat provider
    # adapter would parse it in `format_assistant_message`. Here we
    # verify the loop policy: the finish_reason alone must not end the
    # loop when a tool call is present.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="function_call",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="stop"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_openai_chat_function_call_without_tool_calls_terminates():
    # `function_call` finish_reason with no actual tool call content is a
    # degenerate legacy response — nothing to execute, so the loop ends.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="done", stop_reason="function_call"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "done"


async def test_openai_chat_unknown_finish_reason_continues_loop():
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="future_openai_value",
        )
    )
    provider.queue(MockLLMResponse(content="done"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_openai_responses_cancelled_terminates_with_stop_reason():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="", stop_reason="cancelled"))
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response"))
    response = await agent.call("hello")

    assert response.stop_reason == "cancelled"


async def test_openai_responses_failed_terminates_with_stop_reason():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="error", stop_reason="failed"))
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response"))
    response = await agent.call("hello")

    assert response.stop_reason == "failed"


async def test_google_stop_without_tool_calls_terminates_with_text():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="hello", stop_reason="STOP"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "hello"
    assert response.stop_reason == "finish"


async def test_google_unspecified_with_tool_calls_continues_loop():
    # `FINISH_REASON_UNSPECIFIED` is a placeholder value (the SDK
    # couldn't classify the finish reason). When a valid function_call
    # part is present the model did call a tool — coreouto should still
    # execute it rather than dropping it on the floor.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="FINISH_REASON_UNSPECIFIED",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="STOP"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_google_unspecified_without_tool_calls_terminates():
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="partial", stop_reason="FINISH_REASON_UNSPECIFIED"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.stop_reason == "finish"


# ---------------------------------------------------------------------------
# Mid-loop truncation / recoverable-incomplete scenarios
# ---------------------------------------------------------------------------
# These exercise the "recoverable" branch of the END rule: the provider's
# stop field carries a value that USED to unconditionally end the loop, but
# coreouto now checks has_tool_calls first and executes the calls. The
# original bug (v0.6.0-v0.6.2) dropped tool calls on the floor when a
# response was truncated mid-tool-emission.


async def test_openai_responses_incomplete_with_tool_calls_executes_them():
    # OpenAI Responses can return status="incomplete:max_output_tokens"
    # after the model emitted a function_call item but the run was cut
    # off by the output token cap. The tool call should still be
    # executed instead of being silently dropped.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="incomplete:max_output_tokens",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="completed"))
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_openai_responses_bare_incomplete_with_tool_calls_continues():
    # `status="incomplete"` (no reason) with a tool call present must
    # also continue. Some SDK versions emit this for partial streaming
    # responses.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="incomplete",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="completed"))
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2


async def test_openai_responses_incomplete_content_filter_still_terminates():
    # `incomplete:content_filter` is an unrecoverable safety block —
    # even with tool calls present the loop ends so the caller can
    # surface the issue rather than executing a tool that the provider
    # flagged as potentially unsafe.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="incomplete:content_filter",
        )
    )
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.stop_reason == "incomplete"


async def test_google_unexpected_tool_call_with_tool_calls_continues():
    # `UNEXPECTED_TOOL_CALL` is normally a parse-failure signal, but if
    # the SDK still surfaced the function call to us we should run it.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="UNEXPECTED_TOOL_CALL",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="STOP"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


async def test_google_malformed_function_call_with_tool_calls_continues():
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="MALFORMED_FUNCTION_CALL",
        )
    )
    provider.queue(MockLLMResponse(content="done", stop_reason="STOP"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2


async def test_google_safety_still_terminates_even_with_tool_calls():
    # `SAFETY` is a real unrecoverable block — even with tool calls the
    # loop should end so the caller can surface the safety issue rather
    # than executing a tool the provider refused to deliver.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="SAFETY",
        )
    )
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.stop_reason == "finish"


async def test_anthropic_pause_turn_with_tool_calls_continues():
    # Real-world pause_turn responses can also contain tool_use blocks
    # (the server-side sampling loop paused mid-tool-emission). The loop
    # must continue and execute those tool calls.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="pause_turn",
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"


# ---------------------------------------------------------------------------
# No-tool-call termination
# ---------------------------------------------------------------------------
# The agent loop ends when the model produces a response with no tool
# calls. The response text becomes the final answer. Provider-specific
# natural end-of-turn signals (end_turn, stop, completed, STOP) are mapped
# to Response.stop_reason "finish". Unrecoverable provider signals are
# checked first and surface their specific literal stop_reason.


async def test_text_only_response_terminates_regardless_of_provider_signal():
    # A response with no tool_calls terminates the loop even if the
    # provider's stop_reason is normally associated with continuation
    # (e.g. Anthropic's `tool_use`). The absence of tool calls is the
    # canonical termination signal; the response text becomes the final answer.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="all done", stop_reason="tool_use"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "all done"
    assert response.stop_reason == "finish"


async def test_unrecoverable_termination_surfaces_literal_stop_reason():
    # Unrecoverable provider terminations are checked before tool execution.
    # A text-only response with stop_reason "max_tokens" terminates the
    # loop immediately and surfaces the literal stop_reason.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="", stop_reason="max_tokens"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == ""
    assert response.stop_reason == "max_tokens"

    # Variant: an unrecoverable response that also carries a tool call
    # must still terminate immediately and must NOT execute the tool.
    side_effect: list[str] = []

    @register_tool("echo")
    def echo(msg: str) -> str:
        side_effect.append(msg)
        return f"echo: {msg}"

    provider2 = MockProvider()
    provider2.queue(
        MockLLMResponse(
            content="",
            stop_reason="max_tokens",
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
        )
    )
    register_provider("anthropic", provider2)

    agent2 = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response2 = await agent2.call("hello")

    assert response2.iterations == 1
    assert response2.content == ""
    assert response2.stop_reason == "max_tokens"
    assert side_effect == []
    assert all(m.role != "tool" for m in response2.messages)


async def test_provider_end_turn_terminates_with_text_answer():
    # A text-only response with Anthropic's natural `end_turn` stop_reason
    # terminates the loop; the response text becomes the final answer.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="done", stop_reason="end_turn"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "done"
    assert response.stop_reason == "finish"


async def test_openai_responses_completed_terminates_with_text_answer():
    # A text-only response with OpenAI Responses' natural `completed`
    # status terminates the loop; the response text becomes the final answer.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="done", stop_reason="completed"))
    register_provider("openai-response", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai-response"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "done"
    assert response.stop_reason == "finish"


async def test_google_stop_terminates_with_text_answer():
    # A text-only response with Gemini's natural `STOP` finishReason
    # terminates the loop; the response text becomes the final answer.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="done", stop_reason="STOP"))
    register_provider("google", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="google"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "done"
    assert response.stop_reason == "finish"


async def test_openai_chat_stop_terminates_with_text_answer():
    # A text-only response with OpenAI Chat's natural `stop` finish_reason
    # terminates the loop; the response text becomes the final answer.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="done", stop_reason="stop"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "done"
    assert response.stop_reason == "finish"


async def test_response_with_tool_calls_continues_and_executes_tools():
    # Under the no-tool-call termination policy, a response that still
    # carries tool calls is mid-task. The loop executes those tools and
    # continues; it does NOT terminate that turn.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            content="some text",
            tool_calls=[
                {"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}},
            ],
            stop_reason="tool_use",
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"
    tool_msgs = [m for m in response.messages if m.role == "tool" and m.name == "echo"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == "echo: hi"


# ---------------------------------------------------------------------------
# Unrecoverable provider terminations end the loop immediately
# ---------------------------------------------------------------------------
# Provider-specific stop_reason/status values such as max_tokens, refusal,
# content_filter, SAFETY, failed, cancelled, etc. are checked before tool
# execution. They terminate the loop immediately and surface the specific
# literal on Response.stop_reason.


async def test_unrecoverable_termination_terminates_immediately_without_finish():
    # An unrecoverable provider termination (max_tokens, refusal,
    # content_filter, SAFETY, etc.) ends the loop immediately.
    # The provider refused/truncated/filtered the response, so coreouto
    # does not execute any tool calls it may carry.
    provider = MockProvider()
    provider.queue(MockLLMResponse(content="[filtered]", stop_reason="content_filter"))
    register_provider("openai", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="openai"))
    response = await agent.call("hello")

    assert response.iterations == 1
    assert response.content == "[filtered]"
    assert response.stop_reason == "content_filter"

    # Variant: an unrecoverable response that also carries tool calls
    # must drop those tool calls and terminate without executing them.
    side_effect: list[str] = []

    @register_tool("echo")
    def echo(msg: str) -> str:
        side_effect.append(msg)
        return f"echo: {msg}"

    provider2 = MockProvider()
    provider2.queue(
        MockLLMResponse(
            content="",
            stop_reason="max_tokens",
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
        )
    )
    register_provider("anthropic", provider2)

    agent2 = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response2 = await agent2.call("hello")

    assert response2.iterations == 1
    assert response2.content == ""
    assert response2.stop_reason == "max_tokens"
    assert side_effect == []
    tool_msgs = [m for m in response2.messages if m.role == "tool"]
    assert len(tool_msgs) == 0


# ---------------------------------------------------------------------------
# Responses with tool calls continue the loop
# ---------------------------------------------------------------------------
# A recoverable response that carries tool_calls is a continuation signal:
# the model is mid-task. The loop executes the tool calls and re-prompts.
# Only a response with NO tool calls terminates (or an unrecoverable provider
# signal, which is checked first).


async def test_anthropic_tool_use_stop_reason_with_tool_calls_executes_them():
    # The classic case: `tool_use` stop_reason with actual tool calls.
    # The loop executes the tools and continues; the model gets the result
    # on the next iteration and can then terminate with a text-only response.
    @register_tool("echo")
    def echo(msg: str) -> str:
        return f"echo: {msg}"

    provider = MockProvider()
    provider.queue(
        MockLLMResponse(
            tool_calls=[{"id": "tc1", "name": "echo", "arguments": {"msg": "hi"}}],
            stop_reason="tool_use",
        )
    )
    provider.queue(_terminate_response("done"))
    register_provider("anthropic", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="anthropic", tools=["echo"]))
    response = await agent.call("hello")

    assert response.iterations == 2
    assert response.content == "done"
    # The tool was actually executed (not dropped).
    tool_msgs = [m for m in response.messages if m.role == "tool" and m.name == "echo"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == "echo: hi"


async def test_call_without_user_message_sends_history_as_declared():
    provider = MockProvider(provider_name="mock")
    provider.queue(_terminate_response("continued"))
    register_provider("mock", provider)

    history = [
        Message(role="user", content="start"),
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="t1", name="lookup", arguments={})],
        ),
        Message(role="tool", content="results", tool_call_id="t1", name="lookup"),
    ]
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    response = await agent.call(history=history)

    assert response.content == "continued"
    sent = provider.calls[0]["messages"]
    assert [m.role for m in sent] == ["system", "user", "assistant", "tool"]
    assert sent[-1].content == "results"


async def test_call_without_user_message_and_history_raises():
    provider = MockProvider(provider_name="mock")
    register_provider("mock", provider)

    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    with pytest.raises(ValueError, match="user_message=None"):
        await agent.call()
    assert provider.calls == []


async def test_call_with_user_message_still_appends_after_tool_tail():
    provider = MockProvider(provider_name="mock")
    provider.queue(_terminate_response("ok"))
    register_provider("mock", provider)

    history = [
        Message(role="user", content="start"),
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="t1", name="lookup", arguments={})],
        ),
        Message(role="tool", content="results", tool_call_id="t1", name="lookup"),
    ]
    agent = Agent(AgentConfig(name="test", model="m", provider="mock"))
    await agent.call("new instruction", history=history)

    sent = provider.calls[0]["messages"]
    assert [m.role for m in sent] == ["system", "user", "assistant", "tool", "user"]
    assert sent[-1].content == "new instruction"
