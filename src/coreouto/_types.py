from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

StopReason = Literal[
    "finish",
    "max_iterations",
    "max_tokens",
    "refusal",
    "content_filter",
    "length",
    "incomplete",
    "failed",
    "cancelled",
    "context_window_exceeded",
]


class ToolCall(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TextBlock(BaseModel):
    """A plain text content block."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: Literal["text"] = "text"
    text: str


class ImageBlock(BaseModel):
    """An image content block.

    Exactly one of `data` (raw bytes) or `url` must be set. `mime_type` is
    required when `data` is set; the URL form may omit it.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: Literal["image"] = "image"
    data: bytes | None = None
    url: str | None = None
    mime_type: str | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> ImageBlock:
        if (self.data is None) == (self.url is None):
            raise ValueError("ImageBlock requires exactly one of 'data' or 'url'")
        if self.data is not None and self.mime_type is None:
            raise ValueError("ImageBlock requires 'mime_type' when 'data' is set")
        return self


class DocumentBlock(BaseModel):
    """A document content block (PDF, text, etc.).

    Exactly one of `data` (raw bytes) or `url` must be set. `mime_type` is
    required when `data` is set.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: Literal["document"] = "document"
    data: bytes | None = None
    url: str | None = None
    mime_type: str | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> DocumentBlock:
        if (self.data is None) == (self.url is None):
            raise ValueError("DocumentBlock requires exactly one of 'data' or 'url'")
        if self.data is not None and self.mime_type is None:
            raise ValueError("DocumentBlock requires 'mime_type' when 'data' is set")
        return self


class VideoBlock(BaseModel):
    """A video content block."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: Literal["video"] = "video"
    data: bytes | None = None
    url: str | None = None
    mime_type: str | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> VideoBlock:
        if (self.data is None) == (self.url is None):
            raise ValueError("VideoBlock requires exactly one of 'data' or 'url'")
        if self.data is not None and self.mime_type is None:
            raise ValueError("VideoBlock requires 'mime_type' when 'data' is set")
        return self


class AudioBlock(BaseModel):
    """An audio content block."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    type: Literal["audio"] = "audio"
    data: bytes | None = None
    url: str | None = None
    mime_type: str | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> AudioBlock:
        if (self.data is None) == (self.url is None):
            raise ValueError("AudioBlock requires exactly one of 'data' or 'url'")
        if self.data is not None and self.mime_type is None:
            raise ValueError("AudioBlock requires 'mime_type' when 'data' is set")
        return self


ContentBlock = Annotated[
    TextBlock | ImageBlock | DocumentBlock | VideoBlock | AudioBlock,
    Field(discriminator="type"),
]


class ToolResult(BaseModel):
    """The result of a tool invocation, returned by tool handlers.

    Provide either `content` (plain text) or `blocks` (multimodal), not both.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tool_call_id: str
    content: str | None = None
    blocks: list[ContentBlock] | None = None
    is_error: bool = False

    @model_validator(mode="after")
    def _exactly_one_form(self) -> ToolResult:
        if self.content is not None and self.blocks is not None:
            raise ValueError("ToolResult accepts 'content' or 'blocks', not both")
        if self.content is None and self.blocks is None:
            raise ValueError("ToolResult requires 'content' or 'blocks'")
        return self

    def flatten_text(self) -> str:
        """Concatenate all text content from `content`/`blocks` (best-effort)."""
        if self.content is not None:
            return self.content
        if self.blocks is not None:
            return "".join(block.text for block in self.blocks if isinstance(block, TextBlock))
        return ""


class Usage(BaseModel):
    """Token counts for one provider call, normalised across providers.

    `prompt_tokens` is the full prompt size, including cached tokens
    (Anthropic cache creation + cache read, Gemini tool-use-prompt tokens).
    `completion_tokens` includes reasoning / thinking tokens. `total_tokens`
    is always the sum of the two.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @model_validator(mode="after")
    def _total_matches_sum(self) -> Usage:
        if self.total_tokens != self.prompt_tokens + self.completion_tokens:
            raise ValueError(
                f"total_tokens ({self.total_tokens}) must equal "
                f"prompt_tokens ({self.prompt_tokens}) + "
                f"completion_tokens ({self.completion_tokens})"
            )
        return self


class ErrorRule(BaseModel):
    """A provider error matching rule and its reaction.

    When ``provider.create()`` raises, the loop checks each rule in the
    provider's ``error_handling`` list. A rule matches when all of its set
    fields match the exception (``status_code``, ``content_contains``,
    and/or ``exc_type``). ``exc_type`` matches the exception's class name
    or any base class name in its MRO — e.g. ``"TimeoutError"`` matches
    the builtin and asyncio timeouts. SDK timeout classes do not share a
    common base (openai/anthropic ``APITimeoutError`` and httpx
    ``TimeoutException`` are unrelated), so match each by its own name.
    The first matching rule wins; its ``reaction`` determines what happens:

    - ``"terminate"``: end the loop, return ``message`` as the Response.
    - ``"user_message"``: inject ``message`` as a user message, continue loop.
    - ``"tool_result"``: append ``message`` as an error tool result for the
      last assistant tool calls, continue loop. When there are no preceding
      tool calls, nothing is appended and the loop continues with the
      request unchanged.
    - ``"retry"``: sleep ``retry_after`` seconds, then retry
      ``provider.create()``. Repeats up to ``retry_max`` times with
      ``retry_backoff`` as the delay multiplier. If retries are exhausted,
      the exception propagates.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    status_code: int | None = None
    content_contains: str | None = None
    exc_type: str | None = None
    reaction: Literal["terminate", "tool_result", "user_message", "retry"]
    message: str
    retry_after: float = 1.0
    retry_backoff: float = 1.0
    retry_max: int = 3


class LLMResponse(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage | None = None
    stop_reason: str | None = None
    thinking: str | None = None
    # Structured final answer, set only by providers that select a typed
    # answer (System One providers) instead of generating text. A
    # `coreouto.systemone.SystemOneResult` when set; `None` for chat providers.
    answer: Any | None = None
    raw: Any | None = None


class Message(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[ContentBlock | ToolCall]
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class AgentConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    model: str
    provider: str
    system_prompt: str | None = None
    tools: list[str] = Field(default_factory=list)
    max_iterations: int | None = None
    provider_config: dict[str, Any] = Field(default_factory=dict)
    provider_passthrough: dict[str, Any] = Field(default_factory=dict)
    parallel_tool_calls: bool = False

    @model_validator(mode="after")
    def _reserved_tools_not_user_tools(self) -> AgentConfig:
        from coreouto.tools import RESERVED_TOOL_NAMES

        conflicts = set(self.tools) & RESERVED_TOOL_NAMES
        if conflicts:
            names = ", ".join(sorted(repr(n) for n in conflicts))
            raise ValueError(
                f"{names} are reserved tool names injected automatically by the agent "
                f"loop. Remove them from `tools`."
            )
        return self


class Response(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    content: str
    messages: list[Message]
    iterations: int
    usage: list[Usage] = Field(default_factory=list)
    stop_reason: StopReason = "finish"
    # Structured final answer, set only when the provider ran an
    # answer-format selection phase (System One providers called with
    # `answer_format`). A `coreouto.systemone.SystemOneResult` when set;
    # `None` otherwise. Never synthesized — when no answer format was
    # requested this stays None and `content` may be empty.
    answer: Any | None = None
