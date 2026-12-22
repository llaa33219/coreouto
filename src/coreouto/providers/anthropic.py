from __future__ import annotations

import base64
from typing import Any

from coreouto._types import (
    AudioBlock,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    LLMResponse,
    Message,
    TextBlock,
    ToolCall,
    ToolResult,
    Usage,
    VideoBlock,
)
from coreouto.providers import register_provider
from coreouto.tools import Tool


def _system_text(msg: Message) -> str:
    """Flatten a system message to text (text blocks are joined with newlines)."""
    if isinstance(msg.content, str):
        return msg.content
    parts: list[str] = []
    for block in msg.content:
        if not isinstance(block, TextBlock):
            raise ValueError(f"system message content must be text, got {type(block).__name__}")
        parts.append(block.text)
    return "\n".join(parts)


def _content_block_to_wire(block: ContentBlock | ToolCall) -> dict[str, Any]:
    """Convert one content block to its Anthropic wire shape (shared by user
    messages and tool results)."""
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, ImageBlock):
        if block.data is not None:
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": block.mime_type,
                    "data": base64.b64encode(block.data).decode("ascii"),
                },
            }
        return {"type": "image", "source": {"type": "url", "url": block.url}}
    if isinstance(block, DocumentBlock):
        if block.data is not None:
            return {
                "type": "document",
                "source": {
                    "type": "text",
                    "media_type": block.mime_type,
                    "data": base64.b64encode(block.data).decode("ascii"),
                },
            }
        return {"type": "document", "source": {"type": "url", "url": block.url}}
    if isinstance(block, VideoBlock):
        if block.data is not None:
            return {
                "type": "video",
                "source": {
                    "type": "base64",
                    "media_type": block.mime_type,
                    "data": base64.b64encode(block.data).decode("ascii"),
                },
            }
        return {"type": "video", "source": {"type": "url", "url": block.url}}
    if isinstance(block, AudioBlock):
        if block.data is not None:
            return {
                "type": "audio",
                "source": {
                    "type": "base64",
                    "media_type": block.mime_type,
                    "data": base64.b64encode(block.data).decode("ascii"),
                },
            }
        return {"type": "audio", "source": {"type": "url", "url": block.url}}
    raise ValueError(f"unsupported content block: {type(block).__name__}")


def _user_content(content: str | list[ContentBlock | ToolCall]) -> str | list[dict[str, Any]]:
    """Wire content for a user message: a str keeps today's single text block,
    a block list becomes one wire block per item."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [_content_block_to_wire(block) for block in content]


def _import_anthropic():
    try:
        from anthropic import AsyncAnthropic
    except ImportError as exc:
        raise ImportError(
            "Anthropic SDK not installed. Install with: pip install coreouto[anthropic]"
        ) from exc
    return AsyncAnthropic


class AnthropicProvider:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
        stream: bool = False,
        error_handling: list | None = None,
        timeout: float | None = None,
    ) -> None:
        # timeout: per-request timeout in seconds, forwarded to the SDK client.
        # Ignored when `client` is provided (configure it on the client itself).
        if client is not None:
            self._client = client
        else:
            client_cls = _import_anthropic()
            client_kwargs: dict[str, Any] = {"api_key": api_key, "base_url": base_url}
            if timeout is not None:
                client_kwargs["timeout"] = timeout
            self._client = client_cls(**client_kwargs)
        # Stream over the wire, reassemble into the same `Message` shape.
        # Works around the SDK's pre-flight ValueError for high max_tokens
        # ("Streaming is required for operations that may take longer than
        # 10 minutes"). Result is identical to the non-streaming path.
        self._stream = stream
        self.error_handling = error_handling

    def _build_request(
        self,
        messages: list[Message],
        *,
        tools: list[Tool] | None,
        system_prompt: str | None,
    ) -> tuple[list[dict[str, Any]], str | None, list[dict[str, Any]]]:
        """Wire messages, system string and tools for one request.

        Shared by `create()` and `count_tokens()` so the two cannot drift.
        """
        system_parts: list[str] = []
        anthropic_messages: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append(_system_text(msg))
                continue
            if msg.role == "user":
                anthropic_messages.append(
                    {
                        "role": "user",
                        "content": _user_content(msg.content),
                    }
                )
                continue
            if msg.role == "assistant":
                content: list[dict[str, Any]] = []
                if isinstance(msg.content, str):
                    if msg.content:
                        content.append({"type": "text", "text": msg.content})
                else:
                    for item in msg.content:
                        if isinstance(item, TextBlock):
                            content.append({"type": "text", "text": item.text})
                        elif isinstance(item, ToolCall):
                            content.append(
                                {
                                    "type": "tool_use",
                                    "id": item.id,
                                    "name": item.name,
                                    "input": item.arguments,
                                }
                            )
                if msg.tool_calls:
                    seen = {
                        item.id
                        for item in (msg.content if not isinstance(msg.content, str) else [])
                        if isinstance(item, ToolCall)
                    }
                    for tc in msg.tool_calls:
                        if tc.id in seen:
                            continue
                        content.append(
                            {
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": tc.arguments,
                            }
                        )
                anthropic_messages.append({"role": "assistant", "content": content})
                continue
            if msg.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": msg.content,
                }
                if (
                    anthropic_messages
                    and anthropic_messages[-1]["role"] == "user"
                    and anthropic_messages[-1]["content"]
                    and anthropic_messages[-1]["content"][0].get("type") == "tool_result"
                ):
                    anthropic_messages[-1]["content"].append(block)
                else:
                    anthropic_messages.append({"role": "user", "content": [block]})
                continue

        system_str = system_prompt
        if system_str is None and system_parts:
            system_str = "\n".join(system_parts)

        anthropic_tools = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in (tools or [])
        ]
        return anthropic_messages, system_str, anthropic_tools

    async def create(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[Tool] | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        anthropic_messages, system_str, anthropic_tools = self._build_request(
            messages, tools=tools, system_prompt=system_prompt
        )

        max_tokens = kwargs.pop("max_tokens", 1024)
        use_stream = kwargs.pop("stream", self._stream)
        on_stream_text = kwargs.pop("_on_stream_text", None)
        on_stream_thinking = kwargs.pop("_on_stream_thinking", None)

        request_kwargs = dict(
            model=model,
            system=system_str,
            messages=anthropic_messages,
            tools=anthropic_tools if anthropic_tools else None,
            max_tokens=max_tokens,
            **kwargs,
        )

        if use_stream:
            async with self._client.messages.stream(**request_kwargs) as manager:
                if on_stream_text is not None or on_stream_thinking is not None:
                    async for event in manager:
                        if event.type == "content_block_delta":
                            if event.delta.type == "text_delta" and on_stream_text is not None:
                                await on_stream_text(event.delta.text)
                            elif (
                                event.delta.type == "thinking_delta"
                                and on_stream_thinking is not None
                            ):
                                await on_stream_thinking(event.delta.thinking)
                resp = await manager.get_final_message()
        else:
            resp = await self._client.messages.create(**request_kwargs)

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content or []:
            if block.type == "text":
                text_parts.append(block.text or "")
            elif block.type == "thinking":
                thinking_parts.append(block.thinking or "")
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id or "",
                        name=block.name or "",
                        arguments=dict(block.input) if block.input else {},
                    )
                )

        # Total input tokens = input_tokens + cache_creation_input_tokens +
        # cache_read_input_tokens (Anthropic reports cached tokens separately,
        # so `input_tokens` alone under-counts the prompt). Cache fields are
        # absent when caching is unused.
        prompt_tokens = (
            resp.usage.input_tokens
            + (getattr(resp.usage, "cache_creation_input_tokens", None) or 0)
            + (getattr(resp.usage, "cache_read_input_tokens", None) or 0)
        )
        completion_tokens = resp.usage.output_tokens
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

        return LLMResponse(
            content="".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=getattr(resp, "stop_reason", None),
            thinking="".join(thinking_parts) if thinking_parts else None,
            raw=resp,
        )

    async def count_tokens(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[Tool] | None = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> int | None:
        """Input tokens of `messages` per Anthropic's token counting API.

        Measures exactly what `create()` would send (same wire builder). Only a
        caller invokes this — coreouto never counts tokens on its own.
        """
        anthropic_messages, system_str, anthropic_tools = self._build_request(
            messages, tools=tools, system_prompt=system_prompt
        )
        request_kwargs: dict[str, Any] = {"model": model, "messages": anthropic_messages}
        # count_tokens has no Optional for these: omit rather than send null.
        if system_str is not None:
            request_kwargs["system"] = system_str
        if anthropic_tools:
            request_kwargs["tools"] = anthropic_tools
        request_kwargs.update(kwargs)
        resp = await self._client.messages.count_tokens(**request_kwargs)
        return resp.input_tokens

    def format_assistant_message(self, response: LLMResponse) -> Message:
        tool_calls = list(response.tool_calls) if response.tool_calls else None
        if not tool_calls:
            return Message(
                role="assistant",
                content=response.content or "",
                tool_calls=None,
            )
        # Build a list that interleaves text and tool_use blocks in the order
        # the model emitted them, so the next LLM call sees the same
        # text/tool_use ordering it produced (esp. important when the model
        # emits text -> tool_use -> text in a single turn).
        blocks: list[ContentBlock | ToolCall] = []
        if response.content:
            blocks.append(TextBlock(text=response.content))
        for tc in tool_calls:
            blocks.append(tc)
        return Message(
            role="assistant",
            content=blocks,
            tool_calls=tool_calls,
        )

    def format_tool_result(self, tool_call: ToolCall, result: ToolResult) -> Message:
        if result.blocks is not None:
            wire_blocks = [_content_block_to_wire(block) for block in result.blocks]
            return Message.model_construct(
                role="tool",
                content=wire_blocks,
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )
        assert result.content is not None  # ToolResult requires content or blocks
        return Message(
            role="tool",
            content=result.content,
            tool_call_id=tool_call.id,
            name=tool_call.name,
        )


def register(
    api_key: str | None = None,
    base_url: str | None = None,
    name: str = "anthropic",
    timeout: float | None = None,
) -> None:
    register_provider(name, AnthropicProvider(api_key=api_key, base_url=base_url, timeout=timeout))
