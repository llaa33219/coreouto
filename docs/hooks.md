# Hooks

Hooks let you inject behavior at specific points in the agent loop without modifying the core. Register a function for an event and it fires every time that event occurs.

## The fourteen events

| Event              | When it fires                        | Keyword arguments                                      |
|--------------------|--------------------------------------|--------------------------------------------------------|
| `before_llm_call`  | Before each LLM request              | `messages`, `model`, `tools`                           |
| `on_provider_settings` | After the provider settings are fully resolved, before the call (read-only) | `messages`, `model`, `tools`, `settings` |
| `before_provider_call` | Once per loop iteration, before that iteration's first `provider.create()` call (live, mutable) | `messages`, `model`, `tools`, `settings` |
| `on_count_tokens` | Once per loop iteration, right after `before_provider_call` and before the call (live, mutable) | `provider`, `messages`, `model`, `tools`, `settings` |
| `after_llm_call`   | After each LLM response              | `response`, `messages`                                 |
| `on_stream_text`   | For each text fragment during streaming | `text`, `messages`, `model`                         |
| `on_stream_thinking` | For each reasoning fragment during streaming | `text`, `messages`, `model`                     |
| `on_thinking`      | After each LLM call that produced reasoning | `thinking`, `messages`, `model`                 |
| `before_tool_call` | Before each tool executes            | `name`, `arguments`                                    |
| `after_tool_call`  | After each tool result               | `name`, `result`                                       |
| `on_iteration`     | At the end of each loop iteration    | `iteration`, `messages`, `response`                    |
| `on_finish`        | When the loop terminates (text content with no tool calls, or an unrecoverable provider termination) | `content`, `messages`, `iterations` |
| `on_user_injection`| When a user message is injected via `Agent.inject_user_message` | `message`, `messages` |
| `on_provider_error`| When a provider error matches an `error_handling` rule | `error`, `status_code`, `error_message`, `reaction`, `reaction_message`, `messages`, `model` |

### The on_provider_settings and before_provider_call events

These two fire once per loop iteration, after `before_llm_call` and after every provider setting has been resolved — the normalized `provider_config`, the `provider_passthrough` overlay and coreouto's own keys — but **before** that iteration's first `provider.create()` call. They let a hook read or rewrite the complete outgoing provider settings:

- `on_provider_settings` is the read-only view. `settings` is a `types.MappingProxyType` snapshot, and `messages` / `tools` are copies of the loop's lists. A hook therefore cannot add, remove or replace entries in any of them — a logging or auditing hook cannot alter the call by accident. The copies are shallow: the objects *inside* `messages` and `tools` are the same objects the loop uses, so do not mutate those either.
- `before_provider_call` receives the **live** objects the provider is about to be called with. Hooks act by mutating them in place — `trigger()` discards return values:
  - `settings` — the live `dict` of keyword arguments. Add, overwrite or delete keys freely.
  - `messages` — the live list; append, replace or edit entries.
  - `tools` — the live list of `Tool`; filter it in place (`tools[:] = ...`).
  - `model` — the model string. It is an immutable `str`, so replace it by writing `settings["model"]`.

`settings` carries coreouto's own keys alongside the provider's: `system_prompt`, `answer_format` (only when one was requested; only meaningful on a `SystemOneProvider` — the four LLM providers forward it as an unknown kwarg), `_on_stream_text` / `_on_stream_thinking` (only on streaming providers) and `stream` (every provider reads it). A hook may change any of them.

A `before_provider_call` hook may also set `messages`, `tools` or `system_prompt` through `settings` — those win over the loop's own call arguments. For this reason `provider_passthrough` rejects the keys `messages`, `model` and `tools` with a `ValueError` before any hook runs: a value configured there would silently override what the loop owns. Change them per call from a `before_provider_call` hook instead.

Two things to keep in mind:

- **`tools` shapes what the model is *offered*, not what it may *call*.** Filtering `tools` changes the list sent to the provider, but a tool call for a filtered-out name still executes: tool execution always resolves the name from the global registry, not from the list the provider was given. Use `before_tool_call` to observe or `error_handling` to react if you need to control execution.
- **Do not replace the transcript via `settings["messages"]`.** The loop appends the assistant message and tool results to its own list, so a replacement desynchronises the provider's view from the transcript the loop maintains — edit `messages` in place instead.

Both events fire **once per iteration, not per retry**: when an `error_handling` rule retries the call, the retry reuses the same already-mutated objects, so a change is never applied twice. (The `user_message` and `tool_result` reactions `continue` the loop, which starts a new iteration and fires the hooks again — once each.) An exception raised in either hook propagates out of `Agent.call()` and the provider is never reached.

```python
def route_by_budget(*, model, settings, **kwargs):
    if settings.get("max_tokens", 0) > 4000:
        settings["model"] = "cheap-fallback-model"

co.register_hook(co.BEFORE_PROVIDER_CALL, route_by_budget)

def audit_settings(*, model, settings, **kwargs):
    print(f"{model} <- {dict(settings)}")

co.register_hook(co.ON_PROVIDER_SETTINGS, audit_settings)
```

### The on_count_tokens event

Fires once per loop iteration, immediately after `before_provider_call` and before that iteration's first `provider.create()` call. It hands a hook the same live objects as `before_provider_call` — `messages`, `model`, `tools`, `settings` — plus the `provider` object itself, so the hook can count tokens through the provider's **own** counting API:

```python
async def budget_check(*, provider, messages, model, tools, settings, **kwargs):
    count = getattr(provider, "count_tokens", None)
    if count is None:
        return  # this provider has no counting API (Chat Completions)
    # The live history as it is about to be sent...
    now = await count(messages, model=model, tools=tools)
    # ...or any other list: a hypothetical next turn, sized before it exists.
    nxt = await count([*messages, Message(role="user", content="...")], model=model)
    settings["max_tokens"] = min(settings.get("max_tokens", 4096), WINDOW - now)

co.register_hook(co.ON_COUNT_TOKENS, budget_check)
```

- `provider.count_tokens(messages, *, model, tools=None, system_prompt=None, **kwargs)` is an **optional** method — deliberately not part of the 3-method `Provider` protocol — so always discover it with `getattr(provider, "count_tokens", None)`. It measures exactly what `provider.create()` would send (the same message builder) and returns the server's input-token count as an `int` (`None` if the server returns none). It accepts any message list, which is what lets a hook size a hypothetical turn.
- **coreouto never counts tokens on its own.** The event only hands the hook the objects; whether to count, when, and what (the current history, the next turn, or nothing at all) is entirely the caller's decision. A hook that does nothing costs no request.
- Like the other per-iteration events it fires **once per iteration, not per retry**, and an exception raised in the hook propagates out of `Agent.call()` before the provider is called.
- It exists on `anthropic`, `openai-response` and `google`. **OpenAI Chat Completions (`openai`) has no counting API**, so `count_tokens` is absent there and `getattr` returns `None` — fall back to an estimate or use the `openai-response` provider if you need exact counts.

## System One provider events

These three fire only for agents running on a `SystemOneProvider` (see [System One models](systemone.md)):

| Event               | When it fires                                             | Keyword arguments          |
|---------------------|-----------------------------------------------------------|----------------------------|
| `before_turn_input` | Before the `turn_input` callback is invoked each turn     | `messages`                 |
| `on_turn_input`     | After `turn_input` returns, before the blocks are routed  | `blocks`, `messages`       |
| `on_goal_complete`  | When the model declares the goal complete, before the answer-selection phase | `state`, `result`, `model` |

- `on_turn_input` receives the **live** `blocks` list — hooks may mutate it in place (filter, replace, annotate) to modify what the model sees that turn, the same pattern `auto_summarize_hook` uses for `messages`.
- `on_goal_complete` fires whether or not an `answer_format` was requested. `result` is the `SystemOneResult` of the goal check.
- Per-turn System One results need no dedicated event: they ride `after_llm_call` as `response.raw` (and the answer-phase result as `response.answer`). The `systemone_collection_hook` recipe in `coreouto.contrib.hooks` collects them for you.

### The on_finish event

Fires when the loop terminates, which happens when the model produces a response with text content and no tool calls (a clean termination — the assistant text is the final answer) or when an unrecoverable provider termination is reached (`max_tokens` / `length` / `refusal` / `model_context_window_exceeded` / `content_filter` / `incomplete:content_filter` / `SAFETY` / `failed` / `cancelled`). The `content` kwarg is the final answer — the assistant text from the terminating response, or the response text as a fallback when the loop ended via a provider termination. See [Agent](agent.md#tracking-finish-events-with-hooks) for usage.

### The on_provider_error event

Fires when `provider.create()` raises and a matching `error_handling` rule is found on the provider. The kwargs carry everything you need to observe what happened and how it will be handled:

- `error` — the raw exception object.
- `status_code` — extracted from `exception.status_code` or `exception.code` (HTTP status, or `None`).
- `error_message` — extracted from `exception.message` or `str(exception)`.
- `reaction` — what will be done: `"terminate"`, `"user_message"`, or `"tool_result"`.
- `reaction_message` — the message string from the matched `ErrorRule`.
- `messages`, `model` — conversation context.

```python
def log_error(*, status_code, error_message, reaction, reaction_message, **kwargs):
    print(f"HTTP {status_code}: {error_message} → {reaction}: {reaction_message}")

co.register_hook(co.ON_PROVIDER_ERROR, log_error)
```

The hook fires **after** the rule is matched but **before** the reaction is executed. If no rule matches (or the provider has no `error_handling`), the hook does not fire and the exception propagates. See [Agent — Provider error handling](agent.md#provider-error-handling).

### The on_stream_text event

Fires for each text fragment the model emits **during a streaming LLM call** (only when the provider's `stream=True`). The `text` kwarg is the incremental string fragment (not the full text so far). This is useful for real-time UI updates like a typing effect. Only fires on providers that support streaming — see [Providers — Streaming transport](providers.md#streaming-transport).

```python
from coreouto.contrib.hooks import stream_printer_hook

co.register_hook(co.ON_STREAM_TEXT, stream_printer_hook())
```

### The on_stream_thinking event

Fires for each reasoning/thinking fragment during a streaming call (only when `stream=True` and the model produces reasoning). The `text` kwarg is the incremental reasoning fragment. Useful for displaying the model's thought process in real time:

```python
import sys
from coreouto.contrib.hooks import thinking_printer_hook

co.register_hook(co.ON_STREAM_THINKING, thinking_printer_hook())
```

### The on_thinking event

Fires after each LLM call when the model produced reasoning/thinking content (non-streaming and streaming alike). The `thinking` kwarg is the complete reasoning text for that turn. Fires only when `response.thinking` is non-empty — providers that don't produce reasoning never trigger it.

```python
def log_thinking(*, thinking, model, **kwargs):
    print(f"[{model} reasoning] {thinking[:100]}...")

co.register_hook(co.ON_THINKING, log_thinking)
```

Reasoning is also available on `response.thinking` in the `after_llm_call` hook and on the final `Response`.

## Registering a hook

Pass the event name and a callable:

```python
import coreouto as co

def log_llm_call(messages, model, tools, **kwargs):
    print(f"Calling {model} with {len(messages)} messages")

co.register_hook("before_llm_call", log_llm_call)
```

Hooks can be sync or async:

```python
async def async_log(messages, model, tools, **kwargs):
    # e.g., write to an async logging service
    print(f"Calling {model}")

co.register_hook("before_llm_call", async_log)
```

Hooks should accept `**kwargs` to stay forward-compatible if new arguments are added.

## Ordering

Hooks fire in the order they were registered. Register your logging hook first and your metrics hook second, and logging happens first:

```python
co.register_hook("after_llm_call", log_response)    # fires first
co.register_hook("after_llm_call", track_metrics)    # fires second
```

## Inspecting and clearing hooks

```python
hooks = co.get_hooks("before_llm_call")  # => [log_llm_call, async_log]

co.clear_hooks("after_llm_call")   # clear one event
co.clear_hooks()                    # clear all events
```

## Contrib hooks

`coreouto.contrib.hooks` ships eleven ready-made hook factories. They're opt-in: import and register the ones you need.

### Token collection

Collects token usage from every LLM call into a list:

```python
from coreouto.contrib.hooks import token_collection_hook

hook, usage_log = token_collection_hook()
co.register_hook("after_llm_call", hook)

# After the agent runs:
# usage_log => [Usage(prompt_tokens=..., ...), ...]
```

### Auto-summarize

Summarizes the message history when total tokens exceed a threshold. You provide the summarization function:

```python
from coreouto.contrib.hooks import auto_summarize_hook

def my_summarizer(messages):
    # Return a shorter list of messages
    return messages[:1] + messages[-2:]

hook = auto_summarize_hook(threshold=100_000, summarize_fn=my_summarizer)
co.register_hook("on_iteration", hook)
```

See `examples/24_auto_summarize.py` for a runnable demo, and `examples/23_loop_history_summarization.py` for carrying the compacted transcript into the next call's history.

### Token limit warning

Prints (or calls a function) when a single response exceeds a token limit:

```python
from coreouto.contrib.hooks import token_limit_warning_hook

hook = token_limit_warning_hook(limit=8000)
co.register_hook("after_llm_call", hook)
# Prints: "WARNING: token limit 8000 exceeded, current 12500"
```

With a custom callback:

```python
def on_limit(usage):
    raise RuntimeError(f"Token limit exceeded: {usage.total_tokens}")

hook = token_limit_warning_hook(limit=8000, callback=on_limit)
co.register_hook("after_llm_call", hook)
```

### Iteration notification

Prints (or calls a function) every N iterations:

```python
from coreouto.contrib.hooks import iteration_notification_hook

hook = iteration_notification_hook(every=10)
co.register_hook("on_iteration", hook)
# Prints: "INFO: reached iteration 10"
```

### Tool usage collection

Records every tool call with its result:

```python
from coreouto.contrib.hooks import tool_usage_collection_hook

hook, log = tool_usage_collection_hook()
co.register_hook("after_tool_call", hook)

# After the agent runs:
# log => [("search", "Results for: ...", False), ...]
```

Each entry is a tuple of `(tool_name, result_content, is_error)`.

### Stream printer

Prints each text fragment to the terminal as it arrives during a streaming call:

```python
from coreouto.contrib.hooks import stream_printer_hook

co.register_hook("on_stream_text", stream_printer_hook())
```

### Thinking printer

Prints each reasoning fragment to the terminal as it arrives during a streaming call:

```python
from coreouto.contrib.hooks import thinking_printer_hook

co.register_hook("on_stream_thinking", thinking_printer_hook())
```

### Activity tracker

Answers "how many seconds since the loop last did anything?" (tool result, API call, iteration, ...). Register the hook on every event you count as activity; each firing resets the clock:

```python
from coreouto.contrib.hooks import activity_tracker_hook

hook, state = activity_tracker_hook()
for event in ("after_llm_call", "after_tool_call", "on_iteration", "on_provider_error"):
    co.register_hook(event, hook)

state.seconds_since_last_activity()  # float, seconds
```

### API call tracker

Answers "how many seconds since the last API request started?" and whether one is in flight right now. Returns a dict of hooks to register:

```python
from coreouto.contrib.hooks import api_call_tracker_hook

hooks, state = api_call_tracker_hook()
for event, fn in hooks.items():
    co.register_hook(event, fn)

state.in_flight                # True between before_llm_call and after_llm_call
state.seconds_since_request()  # float or None (no request yet)
state.seconds_since_response() # float or None (no response yet)
state.last_duration            # seconds the last completed call took
```

`after_llm_call` does not fire on provider errors, so `in_flight` stays `True` through error-rule handling. Register `hooks["after_llm_call"]` on `"on_provider_error"` too if you want errors to close the window.

### Loop progress

Answers "is the loop actively working on something, or is it wedged?":

```python
from coreouto.contrib.hooks import loop_progress_hook

hooks, state = loop_progress_hook()
for event, fn in hooks.items():
    co.register_hook(event, fn)

state.phase               # "llm_call" | "tool_call" | None
state.is_stalled(1800)    # True when no tracked event fired for 1800s
```

`is_stalled` fires whether the loop is hung *inside* an operation (`state.phase` tells you which) or stopped *between* operations. The hooks do not track `on_provider_error` — `phase` stays `"llm_call"` through error-rule retry handling until the next `after_llm_call`. See `examples/27_wakeup.py` for a watchdog that uses all three trackers to restart a dead loop.

All three trackers accept a `clock` parameter (defaults to `time.monotonic`) for testing.

## Writing your own hooks

A hook is any callable that accepts the event's keyword arguments (plus `**kwargs` for safety):

```python
def my_hook(**kwargs):
    # kwargs depend on the event
    # e.g., for "after_tool_call": name, result
    # e.g., for "on_iteration": iteration, messages, response
    pass
```

For stateful hooks, use a closure or a class:

```python
def make_counter():
    count = 0
    def hook(**kwargs):
        nonlocal count
        count += 1
        if count % 5 == 0:
            print(f"Agent has made {count} LLM calls")
    return hook

co.register_hook("after_llm_call", make_counter())
```

Or with a class:

```python
class TimingHook:
    def __init__(self):
        self.call_count = 0

    def __call__(self, **kwargs):
        self.call_count += 1

timer = TimingHook()
co.register_hook("after_llm_call", timer)
# After agent runs: timer.call_count => number of LLM calls
```

## Hook constants

The event name strings are also exported as constants for convenience:

```python
co.BEFORE_LLM_CALL   # "before_llm_call"
co.ON_PROVIDER_SETTINGS  # "on_provider_settings"
co.BEFORE_PROVIDER_CALL  # "before_provider_call"
co.AFTER_LLM_CALL    # "after_llm_call"
co.ON_STREAM_TEXT    # "on_stream_text"
co.ON_STREAM_THINKING  # "on_stream_thinking"
co.ON_THINKING       # "on_thinking"
co.BEFORE_TOOL_CALL  # "before_tool_call"
co.AFTER_TOOL_CALL   # "after_tool_call"
co.ON_ITERATION      # "on_iteration"
co.ON_FINISH         # "on_finish"
co.ON_USER_INJECTION # "on_user_injection"
co.ON_COUNT_TOKENS    # "on_count_tokens"
co.ON_PROVIDER_ERROR  # "on_provider_error"
co.BEFORE_TURN_INPUT  # "before_turn_input"
co.ON_TURN_INPUT      # "on_turn_input"
co.ON_GOAL_COMPLETE   # "on_goal_complete"
```

Use whichever form you prefer. The string literals are more readable in examples; the constants protect against typos.
