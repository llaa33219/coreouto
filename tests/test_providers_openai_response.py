from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from coreouto._types import (
    AudioBlock,
    DocumentBlock,
    ImageBlock,
    LLMResponse,
    Message,
    TextBlock,
    ToolCall,
    ToolResult,
    VideoBlock,
)
from coreouto.providers.openai_response import OpenAIResponseProvider
from coreouto.tools import Tool


@dataclass
class FakeUsage:
    input_tokens: int
    output_tokens: int


@dataclass
class FakeOutputText:
    """Stand-in for openai.types.responses.ResponseOutputText."""

    type: str = "output_text"
    text: str = ""


@dataclass
class FakeResponseItem:
    type: str
    role: str | None = None
    content: list[Any] = field(default_factory=list)
    call_id: str | None = None
    name: str | None = None
    arguments: str | None = None
    text: str | None = None
    summary: list[Any] = field(default_factory=list)


@dataclass
class FakeResponse:
    output: list[FakeResponseItem]
    usage: FakeUsage


class FakeResponseStreamManager:
    def __init__(self, response: FakeResponse, events: list[Any] | None = None) -> None:
        self._response = response
        self._events = events or []

    async def __aenter__(self) -> FakeResponseStreamManager:
        return self

    async def __aiter__(self) -> Any:
        for event in self._events:
            yield event

    async def get_final_response(self) -> FakeResponse:
        return self._response

    async def __aexit__(self, *args: Any) -> bool:
        return False


class FakeResponsesClient:
    def __init__(self, responses: list[FakeResponse] | None = None) -> None:
        self._responses = list(responses or [])
        self._index = 0
        self.calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.stream_events: list[Any] = []

    async def create(
        self,
        *,
        model: str,
        instructions: str | None = None,
        input: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> FakeResponse:
        self.calls.append(
            {
                "model": model,
                "instructions": instructions,
                "input": input,
                "tools": tools,
                "kwargs": kwargs,
            }
        )
        if self._index >= len(self._responses):
            raise AssertionError("FakeResponsesClient exhausted")
        resp = self._responses[self._index]
        self._index += 1
        return resp

    def stream(
        self,
        *,
        model: str,
        instructions: str | None = None,
        input: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> FakeResponseStreamManager:
        self.stream_calls.append(
            {
                "model": model,
                "instructions": instructions,
                "input": input,
                "tools": tools,
                "kwargs": kwargs,
            }
        )
        if self._index >= len(self._responses):
            raise AssertionError("FakeResponsesClient exhausted")
        resp = self._responses[self._index]
        self._index += 1
        return FakeResponseStreamManager(resp, self.stream_events)


class FakeAsyncOpenAI:
    def __init__(self) -> None:
        self.responses = FakeResponsesClient()


@pytest.fixture
def fake_client() -> FakeAsyncOpenAI:
    return FakeAsyncOpenAI()


@pytest.fixture
def provider(fake_client: FakeAsyncOpenAI) -> OpenAIResponseProvider:
    return OpenAIResponseProvider(client=fake_client)


async def test_create_simple_user_message(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="Hello!")],
                    )
                ],
                usage=FakeUsage(input_tokens=5, output_tokens=2),
            )
        ]
    )

    messages = [Message(role="user", content="Say hello")]
    result = await provider.create(messages=messages, model="gpt-4o")

    assert result.content == "Hello!"
    assert result.tool_calls == []
    assert result.usage is not None
    assert result.usage.prompt_tokens == 5
    assert result.usage.completion_tokens == 2
    assert result.usage.total_tokens == 7
    assert result.raw is not None

    call = fake_client.responses.calls[0]
    assert call["model"] == "gpt-4o"
    assert call["instructions"] is None
    assert call["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Say hello"}],
        }
    ]


async def test_create_with_system_prompt(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="OK")],
                    )
                ],
                usage=FakeUsage(input_tokens=3, output_tokens=1),
            )
        ]
    )

    messages = [Message(role="user", content="test")]
    result = await provider.create(messages=messages, model="gpt-4o", system_prompt="Be helpful")

    assert result.content == "OK"
    call = fake_client.responses.calls[0]
    assert call["instructions"] == "Be helpful"


async def test_create_with_system_messages(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="Done")],
                    )
                ],
                usage=FakeUsage(input_tokens=4, output_tokens=1),
            )
        ]
    )

    messages = [
        Message(role="system", content="First instruction"),
        Message(role="system", content="Second instruction"),
        Message(role="user", content="Go"),
    ]
    result = await provider.create(messages=messages, model="gpt-4o")

    assert result.content == "Done"
    call = fake_client.responses.calls[0]
    assert call["instructions"] == "First instruction\nSecond instruction"
    assert len(call["input"]) == 1
    assert call["input"][0]["role"] == "user"


async def test_create_with_system_text_blocks(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="Done")],
                    )
                ],
                usage=FakeUsage(input_tokens=4, output_tokens=1),
            )
        ]
    )

    messages = [
        Message(role="system", content=[TextBlock(text="First"), TextBlock(text="Second")]),
        Message(role="user", content="Go"),
    ]
    await provider.create(messages=messages, model="gpt-4o")

    call = fake_client.responses.calls[0]
    assert call["instructions"] == "First\nSecond"


async def test_create_with_non_text_system_block_raises(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    messages = [
        Message(
            role="system",
            content=[TextBlock(text="x"), ImageBlock(data=b"\x89PNG", mime_type="image/png")],
        ),
        Message(role="user", content="Go"),
    ]
    with pytest.raises(ValueError, match="system message content must be text"):
        await provider.create(messages=messages, model="gpt-4o")


async def test_create_with_system_prompt_and_system_messages(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="Yes")],
                    )
                ],
                usage=FakeUsage(input_tokens=2, output_tokens=1),
            )
        ]
    )

    messages = [
        Message(role="system", content="Context"),
        Message(role="user", content="Q"),
    ]
    result = await provider.create(messages=messages, model="gpt-4o", system_prompt="Base prompt")

    assert result.content == "Yes"
    call = fake_client.responses.calls[0]
    assert call["instructions"] == "Base prompt\nContext"


async def test_create_with_tools(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="OK")],
                    )
                ],
                usage=FakeUsage(input_tokens=10, output_tokens=2),
            )
        ]
    )

    tool = Tool(
        name="get_weather",
        description="Get weather",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        handler=lambda city: "sunny",
    )
    messages = [Message(role="user", content="What's the weather?")]
    result = await provider.create(messages=messages, model="gpt-4o", tools=[tool])

    assert result.content == "OK"
    call = fake_client.responses.calls[0]
    assert call["tools"] == [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]


async def test_create_with_tool_result_message(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="Thanks")],
                    )
                ],
                usage=FakeUsage(input_tokens=5, output_tokens=2),
            )
        ]
    )

    messages = [
        Message(role="user", content="Call tool"),
        Message(
            role="tool",
            content='{"temp": 72}',
            tool_call_id="call_123",
            name="get_weather",
        ),
    ]
    result = await provider.create(messages=messages, model="gpt-4o")

    assert result.content == "Thanks"
    call = fake_client.responses.calls[0]
    assert call["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Call tool"}],
        },
        {
            "type": "function_call_output",
            "call_id": "call_123",
            "output": '{"temp": 72}',
        },
    ]


async def test_create_with_assistant_tool_calls(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="function_call",
                        call_id="call_456",
                        name="search",
                        arguments=json.dumps({"query": "cats"}),
                    )
                ],
                usage=FakeUsage(input_tokens=8, output_tokens=4),
            )
        ]
    )

    messages = [
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="call_456", name="search", arguments={"query": "cats"})],
        ),
    ]
    result = await provider.create(messages=messages, model="gpt-4o")

    call = fake_client.responses.calls[0]
    assert call["input"] == [
        {
            "type": "function_call",
            "call_id": "call_456",
            "name": "search",
            "arguments": json.dumps({"query": "cats"}),
        }
    ]
    assert result.content == ""
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_456"
    assert result.tool_calls[0].name == "search"
    assert result.tool_calls[0].arguments == {"query": "cats"}


async def test_create_with_assistant_text_and_tool_calls(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="Let me search.")],
                    ),
                    FakeResponseItem(
                        type="function_call",
                        call_id="call_789",
                        name="search",
                        arguments=json.dumps({"query": "dogs"}),
                    ),
                ],
                usage=FakeUsage(input_tokens=6, output_tokens=5),
            )
        ]
    )

    messages = [Message(role="user", content="Search")]
    result = await provider.create(messages=messages, model="gpt-4o")

    assert result.content == "Let me search."
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_789"
    assert result.tool_calls[0].name == "search"
    assert result.tool_calls[0].arguments == {"query": "dogs"}


async def test_create_with_multiple_function_calls(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="function_call",
                        call_id="call_a",
                        name="tool_a",
                        arguments=json.dumps({"x": 1}),
                    ),
                    FakeResponseItem(
                        type="function_call",
                        call_id="call_b",
                        name="tool_b",
                        arguments=json.dumps({"y": 2}),
                    ),
                ],
                usage=FakeUsage(input_tokens=4, output_tokens=6),
            )
        ]
    )

    messages = [Message(role="user", content="Do it")]
    result = await provider.create(messages=messages, model="gpt-4o")

    assert result.content == ""
    assert len(result.tool_calls) == 2
    assert result.tool_calls[0].id == "call_a"
    assert result.tool_calls[1].id == "call_b"


def test_format_assistant_message_text_only(provider: OpenAIResponseProvider) -> None:
    response = LLMResponse(content="Hello there")
    msg = provider.format_assistant_message(response)

    assert msg.role == "assistant"
    assert msg.content == "Hello there"
    assert msg.tool_calls is None


def test_format_assistant_message_with_tool_calls(
    provider: OpenAIResponseProvider,
) -> None:
    response = LLMResponse(
        content="Using tool",
        tool_calls=[
            ToolCall(id="tc_1", name="calc", arguments={"a": 1}),
        ],
    )
    msg = provider.format_assistant_message(response)

    assert msg.role == "assistant"
    assert msg.content == "Using tool"
    assert msg.tool_calls is not None
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "tc_1"
    assert msg.tool_calls[0].name == "calc"
    assert msg.tool_calls[0].arguments == {"a": 1}


def test_format_tool_result(provider: OpenAIResponseProvider) -> None:
    tool_call = ToolCall(id="tc_99", name="fetch", arguments={"url": "http://x"})
    result = ToolResult(tool_call_id="tc_99", content="data", is_error=False)
    msg = provider.format_tool_result(tool_call, result)

    assert msg.role == "tool"
    assert msg.content == "data"
    assert msg.tool_call_id == "tc_99"
    assert msg.name == "fetch"


def test_format_tool_result_image_data(provider: OpenAIResponseProvider) -> None:
    tool_call = ToolCall(id="tc_img", name="snap", arguments={})
    raw = b"\x89PNG\r\n\x1a\nfake-bytes"
    result = ToolResult(
        tool_call_id="tc_img",
        blocks=[ImageBlock(data=raw, mime_type="image/png")],
        is_error=False,
    )
    msg = provider.format_tool_result(tool_call, result)

    assert msg.role == "tool"
    assert msg.tool_call_id == "tc_img"
    assert msg.name == "snap"
    expected_b64 = base64.b64encode(raw).decode("ascii")
    assert msg.content == [
        {
            "type": "input_image",
            "image_url": f"data:image/png;base64,{expected_b64}",
        }
    ]


def test_format_tool_result_image_url(provider: OpenAIResponseProvider) -> None:
    tool_call = ToolCall(id="tc_img2", name="snap", arguments={})
    result = ToolResult(
        tool_call_id="tc_img2",
        blocks=[ImageBlock(url="https://example.com/cat.png")],
        is_error=False,
    )
    msg = provider.format_tool_result(tool_call, result)

    assert msg.content == [
        {
            "type": "input_image",
            "image_url": "https://example.com/cat.png",
        }
    ]


def test_format_tool_result_text_and_image(provider: OpenAIResponseProvider) -> None:
    tool_call = ToolCall(id="tc_mix", name="describe", arguments={})
    raw = b"\x00\x01\x02"
    result = ToolResult(
        tool_call_id="tc_mix",
        blocks=[
            TextBlock(text="look at this:"),
            ImageBlock(data=raw, mime_type="image/jpeg"),
        ],
        is_error=False,
    )
    msg = provider.format_tool_result(tool_call, result)

    expected_b64 = base64.b64encode(raw).decode("ascii")
    assert msg.content == [
        {"type": "input_text", "text": "look at this:"},
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{expected_b64}"},
    ]


def test_format_tool_result_document_data(provider: OpenAIResponseProvider) -> None:
    tool_call = ToolCall(id="tc_doc", name="read_pdf", arguments={})
    raw = b"%PDF-1.4 fake"
    result = ToolResult(
        tool_call_id="tc_doc",
        blocks=[DocumentBlock(data=raw, mime_type="application/pdf")],
        is_error=False,
    )
    msg = provider.format_tool_result(tool_call, result)

    expected_b64 = base64.b64encode(raw).decode("ascii")
    assert msg.content == [
        {
            "type": "input_file",
            "filename": "document.pdf",
            "file_data": expected_b64,
        }
    ]


def test_format_tool_result_document_url(provider: OpenAIResponseProvider) -> None:
    tool_call = ToolCall(id="tc_doc2", name="read_doc", arguments={})
    result = ToolResult(
        tool_call_id="tc_doc2",
        blocks=[DocumentBlock(url="https://example.com/paper.pdf")],
        is_error=False,
    )
    msg = provider.format_tool_result(tool_call, result)

    assert msg.content == [
        {
            "type": "input_file",
            "file_url": "https://example.com/paper.pdf",
        }
    ]


def test_format_tool_result_video_block_raises(provider: OpenAIResponseProvider) -> None:
    tool_call = ToolCall(id="tc_vid", name="rec", arguments={})
    result = ToolResult(
        tool_call_id="tc_vid",
        blocks=[VideoBlock(data=b"\x00", mime_type="video/mp4")],
        is_error=False,
    )
    with pytest.raises(ValueError, match="video/audio"):
        provider.format_tool_result(tool_call, result)


def test_format_tool_result_audio_block_raises(provider: OpenAIResponseProvider) -> None:
    tool_call = ToolCall(id="tc_aud", name="listen", arguments={})
    result = ToolResult(
        tool_call_id="tc_aud",
        blocks=[AudioBlock(data=b"\x00", mime_type="audio/mpeg")],
        is_error=False,
    )
    with pytest.raises(ValueError, match="video/audio"):
        provider.format_tool_result(tool_call, result)


async def test_create_with_multimodal_tool_result(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[FakeOutputText(text="Got it")],
                    )
                ],
                usage=FakeUsage(input_tokens=6, output_tokens=2),
            )
        ]
    )

    raw = b"\x89PNG\r\n"
    tool_call = ToolCall(id="call_mm", name="snap", arguments={})
    tool_msg = provider.format_tool_result(
        tool_call,
        ToolResult(
            tool_call_id="call_mm",
            blocks=[ImageBlock(data=raw, mime_type="image/png")],
            is_error=False,
        ),
    )
    messages = [
        Message(role="user", content="snap this"),
        tool_msg,
    ]
    result = await provider.create(messages=messages, model="gpt-4o")

    assert result.content == "Got it"
    call = fake_client.responses.calls[0]
    expected_b64 = base64.b64encode(raw).decode("ascii")
    assert call["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "snap this"}],
        },
        {
            "type": "function_call_output",
            "call_id": "call_mm",
            "output": [
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{expected_b64}",
                }
            ],
        },
    ]


def _ok_response() -> FakeResponse:
    return FakeResponse(
        output=[
            FakeResponseItem(type="message", role="assistant", content=[FakeOutputText(text="ok")])
        ],
        usage=FakeUsage(input_tokens=1, output_tokens=1),
    )


async def test_create_with_multimodal_user_message(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    """A user message with content blocks becomes input_text / input_image parts."""
    fake_client.responses = FakeResponsesClient(responses=[_ok_response()])
    raw = b"\x89PNG"
    messages = [
        Message(
            role="user",
            content=[TextBlock(text="hi"), ImageBlock(data=raw, mime_type="image/png")],
        )
    ]

    await provider.create(messages=messages, model="gpt-4o")

    expected_b64 = base64.b64encode(raw).decode("ascii")
    call = fake_client.responses.calls[0]
    assert call["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "hi"},
                {"type": "input_image", "image_url": f"data:image/png;base64,{expected_b64}"},
            ],
        }
    ]


async def test_create_multimodal_user_message_url_image_and_document(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    fake_client.responses = FakeResponsesClient(responses=[_ok_response()])
    messages = [
        Message(
            role="user",
            content=[
                ImageBlock(url="https://example.com/cat.png"),
                DocumentBlock(url="https://example.com/paper.pdf"),
                DocumentBlock(data=b"%PDF", mime_type="application/pdf"),
            ],
        )
    ]

    await provider.create(messages=messages, model="gpt-4o")

    call = fake_client.responses.calls[0]
    assert call["input"][0]["content"] == [
        {"type": "input_image", "image_url": "https://example.com/cat.png"},
        {"type": "input_file", "file_url": "https://example.com/paper.pdf"},
        {
            "type": "input_file",
            "filename": "document.pdf",
            "file_data": base64.b64encode(b"%PDF").decode("ascii"),
        },
    ]


async def test_create_str_user_message_wire_shape_unchanged(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    """A plain str user message keeps the exact single input_text part."""
    fake_client.responses = FakeResponsesClient(responses=[_ok_response()])

    await provider.create(messages=[Message(role="user", content="hi")], model="gpt-4o")

    assert fake_client.responses.calls[0]["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    ]


async def test_create_user_message_unsupported_block_raises(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    """video/audio have no Responses input part; the error names the block type."""
    fake_client.responses = FakeResponsesClient(responses=[_ok_response()])
    for block, name in [
        (VideoBlock(url="https://example.com/v.mp4"), "VideoBlock"),
        (AudioBlock(data=b"snd", mime_type="audio/wav"), "AudioBlock"),
        (ToolCall(id="tc1", name="t", arguments={}), "ToolCall"),
    ]:
        with pytest.raises(
            ValueError, match=f"video/audio blocks in user messages \\(got {name}\\)"
        ):
            await provider.create(
                messages=[Message(role="user", content=[TextBlock(text="x"), block])],
                model="gpt-4o",
            )
    assert not fake_client.responses.calls


def test_provider_satisfies_protocol() -> None:
    from coreouto.providers.base import Provider

    fake_client = FakeAsyncOpenAI()
    provider = OpenAIResponseProvider(client=fake_client)
    assert isinstance(provider, Provider)


@dataclass
class TypedOutputText:
    """Mirrors the OpenAI SDK's ResponseOutputText: typed attrs, no .get()."""

    type: str = "output_text"
    text: str = ""


@dataclass
class TypedRefusal:
    """Sibling shape: also a typed object, not a dict."""

    type: str = "refusal"
    refusal: str = ""


async def test_create_parses_typed_response_output_text(
    provider: OpenAIResponseProvider, fake_client: FakeAsyncOpenAI
) -> None:
    """Regression: real OpenAI SDK returns typed objects (ResponseOutputText,
    ResponseOutputRefusal) that have no .get(). Old code did part.get('type')
    and crashed silently on text-only responses.
    """
    fake_client.responses = FakeResponsesClient(
        responses=[
            FakeResponse(
                output=[
                    FakeResponseItem(
                        type="message",
                        role="assistant",
                        content=[
                            TypedOutputText(text="the answer is 42"),
                            TypedRefusal(refusal="nope"),
                            TypedOutputText(text=" and also pi"),
                        ],
                    )
                ],
                usage=FakeUsage(input_tokens=3, output_tokens=2),
            )
        ]
    )

    result = await provider.create(messages=[Message(role="user", content="what?")], model="gpt-4o")

    assert result.content == "the answer is 42 and also pi"


@pytest.mark.asyncio
async def test_stream_off_by_default_uses_create(fake_client):
    provider = OpenAIResponseProvider(client=fake_client)
    fake_client.responses._responses = [
        FakeResponse(
            output=[
                FakeResponseItem(
                    type="message", role="assistant", content=[FakeOutputText(text="ok")]
                )
            ],
            usage=FakeUsage(input_tokens=1, output_tokens=1),
        )
    ]
    await provider.create(messages=[Message(role="user", content="hi")], model="gpt-4o")
    assert fake_client.responses.calls
    assert not fake_client.responses.stream_calls


@pytest.mark.asyncio
async def test_stream_true_routes_to_streaming_path(fake_client):
    provider = OpenAIResponseProvider(client=fake_client, stream=True)
    fake_client.responses._responses = [
        FakeResponse(
            output=[
                FakeResponseItem(
                    type="message", role="assistant", content=[FakeOutputText(text="streamed")]
                )
            ],
            usage=FakeUsage(input_tokens=2, output_tokens=3),
        )
    ]
    result = await provider.create(messages=[Message(role="user", content="hi")], model="gpt-4o")
    assert fake_client.responses.stream_calls
    assert not fake_client.responses.calls
    assert result.content == "streamed"
    assert result.usage.prompt_tokens == 2
    assert result.usage.completion_tokens == 3


@pytest.mark.asyncio
async def test_stream_per_call_override_enables_streaming(fake_client):
    provider = OpenAIResponseProvider(client=fake_client, stream=False)
    fake_client.responses._responses = [
        FakeResponse(
            output=[
                FakeResponseItem(
                    type="message", role="assistant", content=[FakeOutputText(text="ok")]
                )
            ],
            usage=FakeUsage(input_tokens=1, output_tokens=1),
        )
    ]
    await provider.create(
        messages=[Message(role="user", content="hi")], model="gpt-4o", stream=True
    )
    assert fake_client.responses.stream_calls
    assert not fake_client.responses.calls
    assert "stream" not in fake_client.responses.stream_calls[0]["kwargs"]


@pytest.mark.asyncio
async def test_stream_invokes_text_callback(fake_client):
    import types as pytypes

    provider = OpenAIResponseProvider(client=fake_client, stream=True)
    fake_client.responses._responses = [
        FakeResponse(
            output=[
                FakeResponseItem(
                    type="message", role="assistant", content=[FakeOutputText(text="ok")]
                )
            ],
            usage=FakeUsage(input_tokens=1, output_tokens=1),
        )
    ]
    fake_client.responses.stream_events = [
        pytypes.SimpleNamespace(type="response.output_text.delta", delta="Hello "),
        pytypes.SimpleNamespace(type="response.output_text.delta", delta="world"),
    ]
    received: list[str] = []

    async def cb(text: str) -> None:
        received.append(text)

    await provider.create(
        messages=[Message(role="user", content="hi")], model="gpt-4o", _on_stream_text=cb
    )
    assert received == ["Hello ", "world"]


@pytest.mark.asyncio
async def test_create_extracts_reasoning_summary(fake_client):
    provider = OpenAIResponseProvider(client=fake_client)
    fake_client.responses._responses = [
        FakeResponse(
            output=[
                FakeResponseItem(
                    type="reasoning",
                    summary=[FakeResponseItem(type="summary_text", text="Step 1: analyze.")],
                ),
                FakeResponseItem(
                    type="message",
                    role="assistant",
                    content=[FakeOutputText(text="The answer.")],
                ),
            ],
            usage=FakeUsage(input_tokens=5, output_tokens=3),
        )
    ]
    result = await provider.create(messages=[Message(role="user", content="hi")], model="gpt-4o")
    assert result.thinking is not None
    assert "analyze" in result.thinking


@pytest.mark.asyncio
async def test_stream_invokes_thinking_callback(fake_client):
    import types as pytypes

    provider = OpenAIResponseProvider(client=fake_client, stream=True)
    fake_client.responses._responses = [
        FakeResponse(
            output=[
                FakeResponseItem(
                    type="message", role="assistant", content=[FakeOutputText(text="ok")]
                )
            ],
            usage=FakeUsage(input_tokens=1, output_tokens=1),
        )
    ]
    fake_client.responses.stream_events = [
        pytypes.SimpleNamespace(type="response.reasoning_summary_text.delta", delta="Reasoning "),
        pytypes.SimpleNamespace(type="response.reasoning_summary_text.delta", delta="done"),
    ]
    received: list[str] = []

    async def cb(text: str) -> None:
        received.append(text)

    await provider.create(
        messages=[Message(role="user", content="hi")], model="gpt-4o", _on_stream_thinking=cb
    )
    assert received == ["Reasoning ", "done"]


def test_timeout_forwarded_to_lazily_built_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types as pytypes

    captured: dict[str, Any] = {}

    class RecordingOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    fake_openai = pytypes.ModuleType("openai")
    fake_openai.AsyncOpenAI = RecordingOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    provider = OpenAIResponseProvider(api_key="k", timeout=20.0)
    provider._get_client()
    assert captured["timeout"] == 20.0


def test_timeout_omitted_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types as pytypes

    captured: dict[str, Any] = {}

    class RecordingOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    fake_openai = pytypes.ModuleType("openai")
    fake_openai.AsyncOpenAI = RecordingOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    provider = OpenAIResponseProvider(api_key="k")
    provider._get_client()
    assert "timeout" not in captured


def test_register_forwards_timeout() -> None:
    from coreouto.providers import clear_providers, get_provider
    from coreouto.providers.openai_response import register

    clear_providers()
    register(api_key="k", name="openai-response-timeout", timeout=15.0)
    provider = get_provider("openai-response-timeout")
    assert provider is not None
    assert provider._timeout == 15.0
    clear_providers()
