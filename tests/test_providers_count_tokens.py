"""`count_tokens` on the providers whose SDK exposes a counting API.

The method is OPTIONAL — deliberately not part of the 3-method `Provider`
protocol — and is discovered with `getattr(provider, "count_tokens", None)`.
Each test drives the real provider class against a fake SDK client that
records the call kwargs (no network), and asserts the number the SDK returns
is the number the caller receives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from coreouto._types import Message, TextBlock, ToolCall
from coreouto.providers.base import Provider
from coreouto.tools import Tool

# A known message list: system (str + block list), str user, block-list user,
# an assistant turn with text + tool calls (one duplicated through
# `tool_calls`, which must be de-duplicated), and a tool result.
KNOWN_MESSAGES = [
    Message(role="system", content="You are terse."),
    Message(role="user", content="hello"),
    Message(role="user", content=[TextBlock(text="with blocks")]),
    Message(role="system", content=[TextBlock(text="more"), TextBlock(text="system")]),
    Message(
        role="assistant",
        content=[
            TextBlock(text="calling"),
            ToolCall(id="tc_1", name="search", arguments={"q": "x"}),
        ],
        tool_calls=[
            ToolCall(id="tc_1", name="search", arguments={"q": "x"}),
            ToolCall(id="tc_2", name="search", arguments={"q": "y"}),
        ],
    ),
    Message(role="tool", content="result", tool_call_id="tc_1", name="search"),
    Message(role="tool", content="result 2", tool_call_id="tc_2", name="search"),
]


def _tool() -> Tool:
    return Tool(
        name="search",
        description="Search the web",
        parameters={"type": "object", "properties": {"q": {"type": "string"}}},
        handler=lambda q: q,
    )


# ---------------------------------------------------------------------------
# Anthropic: client.messages.count_tokens -> MessageTokensCount.input_tokens
# ---------------------------------------------------------------------------


@dataclass
class FakeAnthropicCount:
    input_tokens: int = 0


@dataclass
class FakeAnthropicMessages:
    count_calls: list[dict[str, Any]] = field(default_factory=list)
    create_calls: list[dict[str, Any]] = field(default_factory=list)
    result: FakeAnthropicCount = field(default_factory=FakeAnthropicCount)

    async def count_tokens(self, **kwargs: Any) -> FakeAnthropicCount:
        self.count_calls.append(kwargs)
        return self.result

    async def create(self, **kwargs: Any) -> Any:
        self.create_calls.append(kwargs)
        raise AssertionError("create() must not be called by count_tokens()")


@dataclass
class FakeAnthropicClient:
    messages: FakeAnthropicMessages = field(default_factory=FakeAnthropicMessages)


async def test_anthropic_count_tokens_returns_sdk_input_tokens() -> None:
    from coreouto.providers.anthropic import AnthropicProvider

    client = FakeAnthropicClient()
    client.messages.result = FakeAnthropicCount(input_tokens=41)
    provider = AnthropicProvider(client=client)

    assert await provider.count_tokens(KNOWN_MESSAGES, model="claude-x", tools=[_tool()]) == 41

    call = client.messages.count_calls[0]
    assert call["model"] == "claude-x"
    # Same wire builder as create(): system-role messages joined into `system`,
    # everything else into `messages`; tools in Anthropic's input_schema shape.
    assert call["system"] == "You are terse.\nmore\nsystem"
    assert [m["role"] for m in call["messages"]] == ["user", "user", "assistant", "user"]
    assert call["messages"][0] == {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    assert call["messages"][1]["content"] == [{"type": "text", "text": "with blocks"}]
    # The duplicated tc_1 appears once; tc_2 comes from tool_calls.
    tool_uses = [b for b in call["messages"][2]["content"] if b["type"] == "tool_use"]
    assert [b["id"] for b in tool_uses] == ["tc_1", "tc_2"]
    # Consecutive tool results are grouped into one user turn, like create().
    assert [b["tool_use_id"] for b in call["messages"][3]["content"]] == ["tc_1", "tc_2"]
    assert call["tools"] == [
        {
            "name": "search",
            "description": "Search the web",
            "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
        }
    ]
    # No counting request other than the one the caller asked for.
    assert len(client.messages.count_calls) == 1
    assert client.messages.create_calls == []


async def test_anthropic_count_tokens_omits_empty_system_and_tools() -> None:
    """count_tokens' `system` / `tools` params are not Optional in the SDK, so
    they are omitted (not sent as null) when there is nothing to send."""
    from coreouto.providers.anthropic import AnthropicProvider

    client = FakeAnthropicClient()
    provider = AnthropicProvider(client=client)
    await provider.count_tokens([Message(role="user", content="hi")], model="m")

    call = client.messages.count_calls[0]
    assert "system" not in call
    assert "tools" not in call
    assert set(call) == {"model", "messages"}


async def test_anthropic_count_tokens_forwards_extra_kwargs_and_system_prompt() -> None:
    from coreouto.providers.anthropic import AnthropicProvider

    client = FakeAnthropicClient()
    provider = AnthropicProvider(client=client)
    await provider.count_tokens(
        KNOWN_MESSAGES,
        model="m",
        system_prompt="EXPLICIT",
        thinking={"type": "enabled", "budget_tokens": 1024},
    )

    call = client.messages.count_calls[0]
    # An explicit system_prompt wins over system-role messages, as in create().
    assert call["system"] == "EXPLICIT"
    assert call["thinking"] == {"type": "enabled", "budget_tokens": 1024}


# ---------------------------------------------------------------------------
# OpenAI Responses: client.responses.input_tokens.count -> .input_tokens
# ---------------------------------------------------------------------------


@dataclass
class FakeOpenAIInputTokens:
    result: Any = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def count(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.result


@dataclass
class FakeOpenAIResponses:
    input_tokens: FakeOpenAIInputTokens = field(default_factory=FakeOpenAIInputTokens)
    create_calls: list[dict[str, Any]] = field(default_factory=list)

    async def create(self, **kwargs: Any) -> Any:
        self.create_calls.append(kwargs)
        raise AssertionError("create() must not be called by count_tokens()")


@dataclass
class FakeOpenAIResult:
    input_tokens: int = 0


@dataclass
class FakeOpenAIClient:
    responses: FakeOpenAIResponses = field(default_factory=FakeOpenAIResponses)


async def test_openai_response_count_tokens_returns_sdk_input_tokens() -> None:
    from coreouto.providers.openai_response import OpenAIResponseProvider

    client = FakeOpenAIClient()
    client.responses.input_tokens.result = FakeOpenAIResult(input_tokens=73)
    provider = OpenAIResponseProvider(client=client)

    assert await provider.count_tokens(KNOWN_MESSAGES, model="gpt-x", tools=[_tool()]) == 73

    call = client.responses.input_tokens.calls[0]
    assert call["model"] == "gpt-x"
    assert call["instructions"] == "You are terse.\nmore\nsystem"
    # Same wire builder as create(): message items, function_call items and
    # function_call_output items, in order.
    assert [i["type"] for i in call["input"]] == [
        "message",
        "message",
        "message",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
    ]
    assert call["input"][0] == {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "hello"}],
    }
    assert call["input"][3] == {
        "type": "function_call",
        "call_id": "tc_1",
        "name": "search",
        "arguments": '{"q": "x"}',
    }
    assert call["input"][5] == {
        "type": "function_call_output",
        "call_id": "tc_1",
        "output": "result",
    }
    assert call["tools"] == [
        {
            "type": "function",
            "name": "search",
            "description": "Search the web",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        }
    ]
    assert len(client.responses.input_tokens.calls) == 1
    assert client.responses.create_calls == []


async def test_openai_response_count_tokens_without_tools_passes_none() -> None:
    """The SDK's `instructions` / `tools` params are Optional, so the builder's
    None is passed through — the same shape create() sends."""
    from coreouto.providers.openai_response import OpenAIResponseProvider

    client = FakeOpenAIClient()
    client.responses.input_tokens.result = FakeOpenAIResult(input_tokens=5)
    provider = OpenAIResponseProvider(client=client)
    assert await provider.count_tokens([Message(role="user", content="hi")], model="m") == 5

    call = client.responses.input_tokens.calls[0]
    assert call["instructions"] is None
    assert call["tools"] is None
    assert call["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    ]


async def test_openai_response_count_tokens_forwards_extra_kwargs_and_system_prompt() -> None:
    from coreouto.providers.openai_response import OpenAIResponseProvider

    client = FakeOpenAIClient()
    client.responses.input_tokens.result = FakeOpenAIResult(input_tokens=1)
    provider = OpenAIResponseProvider(client=client)
    await provider.count_tokens(
        KNOWN_MESSAGES, model="m", system_prompt="EXPLICIT", truncation="auto"
    )

    call = client.responses.input_tokens.calls[0]
    assert call["instructions"] == "EXPLICIT\nYou are terse.\nmore\nsystem"
    assert call["truncation"] == "auto"


# ---------------------------------------------------------------------------
# Google: client.aio.models.count_tokens -> CountTokensResponse.total_tokens
# ---------------------------------------------------------------------------


@dataclass
class FakeGoogleCountResult:
    total_tokens: int | None = None
    cached_content_token_count: int | None = None


@dataclass
class FakeGoogleModels:
    count_calls: list[dict[str, Any]] = field(default_factory=list)
    generate_calls: list[dict[str, Any]] = field(default_factory=list)
    result: FakeGoogleCountResult = field(default_factory=FakeGoogleCountResult)

    async def count_tokens(self, **kwargs: Any) -> FakeGoogleCountResult:
        self.count_calls.append(kwargs)
        return self.result

    async def generate_content(self, **kwargs: Any) -> Any:
        self.generate_calls.append(kwargs)
        raise AssertionError("generate_content must not be called by count_tokens()")


@dataclass
class FakeGoogleAio:
    models: FakeGoogleModels = field(default_factory=FakeGoogleModels)


@dataclass
class FakeGoogleClient:
    aio: FakeGoogleAio = field(default_factory=FakeGoogleAio)


async def test_google_count_tokens_returns_sdk_total_tokens() -> None:
    from google.genai import types

    from coreouto.providers.google import GoogleProvider

    client = FakeGoogleClient()
    client.aio.models.result = FakeGoogleCountResult(total_tokens=59, cached_content_token_count=0)
    provider = GoogleProvider(client=client)

    assert await provider.count_tokens(KNOWN_MESSAGES, model="gemini-x", tools=[_tool()]) == 59

    call = client.aio.models.count_calls[0]
    assert call["model"] == "gemini-x"
    # Same wire builder as create(): system messages become the system
    # instruction; user/model/user turns follow the transcript.
    config = call["config"]
    assert isinstance(config, types.CountTokensConfig)
    assert config.system_instruction == "You are terse.\nmore\nsystem"
    # Each tool result is its own user turn (the Google wire shape create() sends).
    assert [c.role for c in call["contents"]] == ["user", "user", "model", "user", "user"]
    assert call["contents"][0].parts[0].text == "hello"
    function_calls = [p.function_call for p in call["contents"][2].parts if p.function_call]
    assert [fc.name for fc in function_calls] == ["search", "search"]
    function_responses = [c.parts[0].function_response for c in call["contents"][3:]]
    assert [fr.name for fr in function_responses] == ["search", "search"]
    assert [fr.response["output"] for fr in function_responses] == ["result", "result 2"]
    declarations = config.tools[0].function_declarations
    assert [(d.name, d.parameters_json_schema) for d in declarations] == [
        ("search", {"type": "object", "properties": {"q": {"type": "string"}}})
    ]
    assert len(client.aio.models.count_calls) == 1
    assert client.aio.models.generate_calls == []


async def test_google_count_tokens_without_system_or_tools_omits_config() -> None:
    """Mirrors create(): no config when there is no system instruction and no
    tools, rather than an empty CountTokensConfig."""
    from coreouto.providers.google import GoogleProvider

    client = FakeGoogleClient()
    client.aio.models.result = FakeGoogleCountResult(total_tokens=3)
    provider = GoogleProvider(client=client)
    assert await provider.count_tokens([Message(role="user", content="hi")], model="m") == 3

    call = client.aio.models.count_calls[0]
    assert "config" not in call
    assert set(call) == {"model", "contents"}


async def test_google_count_tokens_none_total_tokens_is_returned_as_none() -> None:
    """`CountTokensResponse.total_tokens` is Optional[int] in the SDK; a None
    comes back as None (the method's declared `int | None`), never as 0."""
    from coreouto.providers.google import GoogleProvider

    client = FakeGoogleClient()
    client.aio.models.result = FakeGoogleCountResult(total_tokens=None)
    provider = GoogleProvider(client=client)
    assert await provider.count_tokens([Message(role="user", content="hi")], model="m") is None


async def test_google_count_tokens_forwards_extra_kwargs_and_system_prompt() -> None:
    from coreouto.providers.google import GoogleProvider

    client = FakeGoogleClient()
    provider = GoogleProvider(client=client)
    await provider.count_tokens(KNOWN_MESSAGES, model="m", system_prompt="EXPLICIT")

    call = client.aio.models.count_calls[0]
    assert call["config"].system_instruction == "EXPLICIT\nYou are terse.\nmore\nsystem"


# ---------------------------------------------------------------------------
# Protocol invariants
# ---------------------------------------------------------------------------


def test_chat_completions_has_no_count_tokens() -> None:
    """OpenAI Chat Completions exposes no counting API, so the method is absent
    there — `getattr` discovery returns None rather than raising."""
    from coreouto.providers.openai import OpenAIProvider

    assert getattr(OpenAIProvider, "count_tokens", None) is None
    # Constructing the real class needs an API key; use a bare instance check
    # through the class to avoid any network/credential dependency.
    assert "count_tokens" not in vars(OpenAIProvider)


def test_count_tokens_is_discoverable_with_getattr_on_supporting_providers() -> None:
    from coreouto.providers.anthropic import AnthropicProvider
    from coreouto.providers.google import GoogleProvider
    from coreouto.providers.openai_response import OpenAIResponseProvider

    for cls in (AnthropicProvider, OpenAIResponseProvider, GoogleProvider):
        assert callable(getattr(cls, "count_tokens", None)), cls


def test_count_tokens_accepts_any_message_list_including_a_hypothetical_turn() -> None:
    """Signature check shared by the three providers: `messages` is positional,
    `model` is keyword-only, `tools` / `system_prompt` optional."""
    import inspect

    from coreouto.providers.anthropic import AnthropicProvider
    from coreouto.providers.google import GoogleProvider
    from coreouto.providers.openai_response import OpenAIResponseProvider

    for cls in (AnthropicProvider, OpenAIResponseProvider, GoogleProvider):
        sig = inspect.signature(cls.count_tokens)
        params = sig.parameters
        assert list(params) == ["self", "messages", "model", "tools", "system_prompt", "kwargs"], (
            cls
        )
        assert params["messages"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert params["model"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["tools"].default is None
        assert params["system_prompt"].default is None


def test_provider_protocol_still_has_exactly_three_methods() -> None:
    protocol_methods = {name for name in dir(Provider) if not name.startswith("_")}
    assert protocol_methods == {"create", "format_assistant_message", "format_tool_result"}
