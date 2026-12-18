"""Example 34: Classifying provider errors with a System One model.

One HTTP status code — 400 above all — carries many different payloads, so
the status alone rarely tells the agent what to do. `ClassifyingProvider`
catches any provider error, extracts the structured fields SDKs attach to it
(`code`, `param`, `type`, `message`, request id) without importing any SDK,
and hands those fields to the TypeSafe System One model ("typesafe") to pick
a class. It re-raises a `ClassifiedError` tagged `[<class>] ...`; declarative
`co.ErrorRule`s match that tag via `content_contains` and pick the reaction:
terminate, retry, tool_result, or user_message. Unclassified ("unknown")
errors have no rule and propagate.

Run with:
    export TYPESAFE_API_KEY=...
    python examples/34_systemone_error_classification.py
"""

from __future__ import annotations

import asyncio
import json
import os

import coreouto as co
from coreouto.systemone.typesafe import register as register_typesafe

BODY_LIMIT = 500
SYSTEMONE_MODEL = "jev-latest"

ERROR_CLASS_QUESTION = co.ChoiceQuestion(
    instructions="Classify the provider failure from its HTTP status and structured error fields.",
    criteria={
        "credentials": "invalid or missing API key, authentication, or permission denied",
        "rate_limit": "rate limit exceeded or account quota exhausted",
        "context_window": "prompt or conversation exceeds the model's context token limit",
        "dangling_tool_call": "assistant tool call in history has no matching tool result",
        "malformed_tool_call": "a tool call in history has invalid arguments or is itself malformed",
        "bad_tool_schema": "tool definition sent to the provider has an invalid parameter schema",
        "content_policy": "request or response blocked by a safety or content policy filter",
        "transient": "temporary server error, overload, timeout, or network fault",
        "unknown": "any other error that does not fit the classes above",
    },
)


def error_details(exc: Exception) -> dict:
    """Extract JSON-safe error fields from an SDK exception without importing it."""
    body = getattr(exc, "body", None)
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            body = None
    error = body.get("error") if isinstance(body, dict) else None
    error = error if isinstance(error, dict) else {}
    return {
        "status_code": getattr(exc, "status_code", None),
        "exception": type(exc).__name__,
        "code": error.get("code") or getattr(exc, "code", None),
        "param": error.get("param") or getattr(exc, "param", None),
        "type": error.get("type") or getattr(exc, "type", None),
        "message": error.get("message") or getattr(exc, "message", None),
        "request_id": getattr(exc, "request_id", None),
        "body": str(exc)[:BODY_LIMIT],
    }


class HttpProviderError(Exception):
    """Stand-in for a provider SDK exception carrying an HTTP status code."""

    def __init__(self, status_code: int, body: dict | str) -> None:
        self.status_code = status_code
        self.body = body
        self.message = str(body)
        self.request_id = "req_example_34"
        super().__init__(f"Error code: {status_code} - {body}")


class ClassifiedError(Exception):
    """A provider error tagged with its System One class."""

    def __init__(
        self, error_class: str, *, status_code: int | None, details: dict, cause: Exception
    ) -> None:
        self.error_class = error_class
        self.status_code = status_code
        self.details = details
        self.message = f"[{error_class}] {cause}"
        super().__init__(self.message)


class ClassifyingProvider:
    """Wraps a provider and classifies create() failures via a System One model."""

    def __init__(
        self, inner, *, model_name: str = "typesafe", systemone_model: str = SYSTEMONE_MODEL
    ) -> None:
        self.inner = inner
        self.model_name = model_name
        self.systemone_model = systemone_model

        # The loop reads _stream and supports_answer_format off the registered provider.
        self._stream = getattr(inner, "_stream", None)
        self.supports_answer_format = getattr(inner, "supports_answer_format", False)
        # tool_result repairs a missing result; on a malformed call in history it
        # leaves the bad call in place and repeats forever (examples/29_malformed_tool_call.py).
        specs = [
            ("[credentials]", "terminate", "Invalid credentials; check the provider API key."),
            ("[rate_limit]", "retry", "Rate limit exceeded or quota exhausted; retrying."),
            ("[context_window]", "terminate", "Context window exceeded; shorten the conversation."),
            (
                "[dangling_tool_call]",
                "tool_result",
                "Missing tool result; returning an error result.",
            ),
            (
                "[malformed_tool_call]",
                "retry",
                "Invalid tool call in history; repair hook cuts it.",
            ),
            ("[bad_tool_schema]", "terminate", "Invalid tool schema; fix the tool definition."),
            ("[content_policy]", "user_message", "Content blocked; ask the user to rephrase."),
            ("[transient]", "retry", "Transient provider or network fault; retrying."),
        ]
        self.error_handling = [
            co.ErrorRule(
                content_contains=tag,
                reaction=reaction,
                message=message,
                retry_after=0.0,
                retry_max=2,
            )
            for tag, reaction, message in specs
        ]

    async def create(self, messages, *, model, tools=None, system_prompt=None, **kwargs):
        try:
            return await self.inner.create(
                messages, model=model, tools=tools, system_prompt=system_prompt, **kwargs
            )
        except Exception as exc:
            details = error_details(exc)
            model_client = co.get_systemone_model(self.model_name)
            result = await model_client.decide(
                details,
                questions={"error_class": ERROR_CLASS_QUESTION},
                model=self.systemone_model,
            )
            kind = result.answers["error_class"].choice
            raise ClassifiedError(
                kind, status_code=details["status_code"], details=details, cause=exc
            ) from exc

    def format_assistant_message(self, response: co.LLMResponse) -> co.Message:
        return self.inner.format_assistant_message(response)

    def format_tool_result(self, tool_call: co.ToolCall, result) -> co.Message:
        return self.inner.format_tool_result(tool_call, result)


class ScriptedProvider:
    """Mock provider that raises `error` once, then answers on the next call."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    async def create(self, messages, *, model, tools=None, system_prompt=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise self.error
        return co.LLMResponse(content=f"answered on call {self.calls}")

    def format_assistant_message(self, response: co.LLMResponse) -> co.Message:
        return co.Message(
            role="assistant",
            content=response.content or "",
            tool_calls=list(response.tool_calls) or None,
        )

    def format_tool_result(self, tool_call: co.ToolCall, result) -> co.Message:
        return co.Message(
            role="tool",
            content=result.content or "",
            tool_call_id=tool_call.id,
            name=tool_call.name,
        )


class StrictToolProvider(ScriptedProvider):
    """Strict provider that re-raises `error` while a malformed call is in history."""

    async def create(self, messages, *, model, tools=None, system_prompt=None, **kwargs):
        self.calls += 1
        for msg in messages:
            if msg.role == "assistant" and any(
                not isinstance(tc.arguments.get("query"), str) for tc in msg.tool_calls or []
            ):
                raise self.error
        return co.LLMResponse(content="recovered: history is clean, answering normally")


def cut_poisoned_turn(messages: list[co.Message]) -> None:
    """Cut the last assistant tool-call turn and its results, then say why.

    Compact pattern from examples/29_malformed_tool_call.py: dropping the
    assistant message alone would leave orphaned tool results.
    """
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "assistant" and messages[i].tool_calls:
            del messages[i:]
            messages.append(
                co.Message(
                    role="user",
                    content=(
                        "Your previous tool call was rejected by the provider (HTTP 400: "
                        "malformed arguments), so that turn was removed. Continue without it."
                    ),
                )
            )
            return


def repair_poisoned_turn(*, error, messages, **_kwargs) -> None:
    """Repair the malformed history in place before the retry sends it."""
    if error.error_class == "malformed_tool_call":
        cut_poisoned_turn(messages)


def log_error(*, status_code, error, error_message, reaction, reaction_message, **_kwargs) -> None:
    details = error.details
    print(
        f"  hook: HTTP {status_code} class={error.error_class} "
        f"code={details['code']} param={details['param']} -> {reaction}"
    )
    print(f"        {error_message} ({reaction_message})")


async def main() -> None:
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if not api_key:
        raise RuntimeError("TYPESAFE_API_KEY is required for this example")

    register_typesafe(api_key=api_key)  # System One model "typesafe"
    co.register_hook(co.ON_PROVIDER_ERROR, log_error)
    co.register_hook(co.ON_PROVIDER_ERROR, repair_poisoned_turn)

    @co.register_tool("lookup")
    def lookup(query: str) -> str:
        """Look up a query."""
        return f"results for {query}"

    def sdk_error(
        status: int, code: str | None, message: str, param: str | None = None
    ) -> Exception:
        err = {"message": message, "type": "invalid_request_error", "param": param, "code": code}
        return HttpProviderError(status, {"error": err})

    def tool_msg(call_id: str, query: object) -> co.Message:
        call = co.ToolCall(id=call_id, name="lookup", arguments={"query": query})
        return co.Message(role="assistant", content="", tool_calls=[call])

    bad = "messages"
    dangling_msg = "An assistant message with 'tool_calls' must be followed by tool messages responding to each tool_call_id."
    malformed_msg = (
        "Invalid value for 'tool_calls[0].function.arguments': expected a string, got integer"
    )
    bad_history = [
        tool_msg("call_2", 123),
        co.Message(role="tool", content="results for 123", tool_call_id="call_2", name="lookup"),
    ]
    cases = [
        ("400 context window", sdk_error(400, "context_length_exceeded", "Too long", bad), None),
        (
            "400 dangling tool call",
            sdk_error(400, None, dangling_msg, bad),
            [tool_msg("call_1", "news")],
        ),
        ("400 malformed tool call", sdk_error(400, None, malformed_msg, bad), bad_history),
        (
            "400 bad tool schema",
            sdk_error(
                400, "invalid_function_parameters", "Bad schema", "tools[0].function.parameters"
            ),
            None,
        ),
        ("400 content policy", sdk_error(400, "content_policy_violation", "Blocked"), None),
        ("400 unexpected payload", sdk_error(400, None, "unexpected upstream payload"), None),
        ("401 bad key", sdk_error(401, "invalid_api_key", "bad key"), None),
        ("403 proxy rate limit", HttpProviderError(403, "rate limit exceeded at proxy"), None),
        ("500 server fault", HttpProviderError(500, "upstream connection reset"), None),
    ]
    for title, error, history in cases:
        print(f"=== {title} ===")
        cls = StrictToolProvider if "malformed" in title else ScriptedProvider
        co.register_provider("classified", ClassifyingProvider(cls(error)))
        agent = co.Agent(
            co.AgentConfig(
                name="classifier-demo",
                model="gpt-4o",
                provider="classified",
                tools=["lookup"],
                max_iterations=3,
            )
        )
        try:
            response = await agent.call(
                None if history else "Summarize the latest news.", history=history
            )
            print(f"  ended: stop_reason={response.stop_reason} content={response.content!r}")
        except Exception as exc:
            print(f"  ended: propagated {type(exc).__name__}: {exc}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
