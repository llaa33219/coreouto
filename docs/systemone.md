# System One models

A System One model does not generate text. Given a `state` and a set of typed `questions`, it returns typed answers with calibrated probabilities — whether something is true, which option to pick, where on a scale something falls. coreouto supports these alongside chat providers, so an agent loop can be *driven by typed selections* instead of prose.

The built-in implementation wraps TypeSafe AI's System One endpoint (Jev) via the official `typesafe-sdk`.

```bash
pip install coreouto[typesafe]
```

## The pieces

- **Questions**: `NoulQuestion` (yes/no, answered as a 0.0–1.0 probability), `ChoiceQuestion` (pick one of enumerated options), `ScoreQuestion` (rate on an ordered scale).
- **`SystemOneModel`**: a 1-method protocol — `decide(state, *, questions, model) -> SystemOneResult`. Register instances with `register_systemone_model(name, model)`.
- **`SystemOneProvider`**: wraps a System One model in the Provider protocol so `Agent` runs on it. Register it like any provider with `register_provider(name, SystemOneProvider(...))`.
- **`answer_format`**: passed to `Agent.call()`, declares the typed questions the final answer must answer.

## How the loop works under a System One provider

Each iteration, `SystemOneProvider` builds a state from the transcript — the goal (system prompt + first user message), the full history of tool selections and results, and the current situation — and asks:

- `goal_complete` (noul): has the goal been fully achieved? At probability ≥ 0.5 the loop ends.
- `next_tool` (choice): which of the registered tools to call next.
- one choice question per required `enum` parameter of each tool, so the model also *selects the arguments*.

If the goal is not complete, the chosen tool call is emitted and executed like any provider's tool call. If it is complete:

- without `answer_format`: the loop ends with an empty `Response.content` — nothing is synthesized. The raw `SystemOneResult` is on `LLMResponse.raw`.
- with `answer_format`: one more `decide()` runs against the full history with your answer questions, and its `SystemOneResult` becomes `Response.answer`.

With **no tools registered**, the agent is in single-answer mode: goal detection is skipped and the `answer_format` questions are answered immediately. (`answer_format` is required in that case — without tools there is nothing else to decide.)

## Example: a System One-driven agent

```python
import coreouto as co
from coreouto.systemone.typesafe import register as register_typesafe

@co.register_tool("restart_service")
def restart_service() -> str:
    """Restart the service."""
    return "restarted; latency 1.1x normal, error rate 0.2%"

@co.register_tool("page_oncall")
def page_oncall() -> str:
    """Page the on-call engineer."""
    return "on-call paged; latency 1.1x normal, error rate 0.2%"

register_typesafe(api_key="...")                    # registers System One model "typesafe"
co.register_provider("jev", co.SystemOneProvider("typesafe"))

preset = co.register_agent_preset(
    "incident", model="jev-latest", provider="jev",
    system_prompt="Resolve the incident with the available tools.",
    tools=["restart_service", "page_oncall"],
    max_iterations=10,
)
response = co.Agent(preset.to_config()).call_sync(
    "API latency is 10x normal.",
    answer_format={
        "resolution": co.ChoiceQuestion(
            instructions="How was the incident resolved?",
            criteria={"auto_remediated": "a tool fixed it", "escalated": "humans paged"},
        ),
    },
)
print(response.answer.answers["resolution"].choice)
```

## Tool compatibility

A System One model can only *select* — it cannot author free-form values. Any tool with a required parameter that has no JSON-schema `enum` is rejected with a clear error at call time:

```
tool 'search' is incompatible with System One providers: parameter 'query'
requires free-form input (no enum). System One models can only select among
enumerated options — give the parameter an enum (e.g. a Literal type) or a
default.
```

Parameters typed as `Literal[...]` map to `enum` automatically (see [Tools](tools.md)), so `def scale(direction: Literal["up", "down"])` works out of the box. Optional non-enum parameters are omitted and their defaults apply.

## Per-turn multimodal input

Some System One models are multimodal — Cloudflare's Clef family is Jev/System One-API compatible and scores images (Clef-omni also audio and video) alongside the state. For agents that must *see* every turn (a UI on screen, a camera feed), pass `turn_input` to `SystemOneProvider`:

```python
def current_screen(messages: list[co.Message]) -> list:
    return [
        co.TextBlock(text=f"active window: {active_window_title()}"),
        co.ImageBlock(data=capture_png(), mime_type="image/png"),
    ]

co.register_provider(
    "clef",
    co.SystemOneProvider("typesafe", turn_input=current_screen),
)
# AgentConfig(model="clef", provider="clef", ...)
```

- The callback runs **every iteration**, including the answer-selection phase, and receives the current transcript. It may be sync or async and may return `None` for turns with nothing to add.
- Text info goes in `TextBlock`s — they are merged into the state as `state["context"]` for that turn. Media goes in `ImageBlock` / `AudioBlock` / `VideoBlock`s — sent as base64 data URIs in the request body (`images` / `audio` / `videos` fields — the System One multimodal extension), not inside `state`. A callback may return both.
- Remote URLs are not accepted by these endpoints: URL-based blocks raise a clear `ValueError`. Pass raw bytes. `DocumentBlock` is rejected likewise — no channel carries it.

Media is sent whenever `turn_input` returns media blocks; an endpoint that does not accept the `images` / `audio` / `videos` fields rejects the request — the default TypeSafe Jev endpoint answers `400 Invalid request.` — so return media only for models that accept it.

## Hooks

System One providers fire three extra events (see [Hooks](hooks.md#system-one-provider-events)):

- `before_turn_input` — observe before the `turn_input` callback runs each turn.
- `on_turn_input` — inspect and **modify** the collected blocks in place before they are routed (drop a screenshot, redact a text field, ...).
- `on_goal_complete` — intercept the moment the goal is declared complete, before the answer-selection phase runs.

Per-turn System One results ride the existing `after_llm_call` event as `response.raw` (the answer-phase result as `response.answer`) — no separate event needed. `coreouto.contrib.hooks.systemone_collection_hook` collects every `SystemOneResult` into a list for you.

## Composing with LLM agents

`agent_as_tool` accepts `answer_format`: the sub-agent runs on a System One provider, selects its final answer in the declared format, and the selections are returned to the parent as a JSON tool result.

```python
co.register_agent_preset("triage", model="jev-latest", provider="jev")
triage = co.agent_as_tool(
    "triage",
    answer_format={
        "team": co.ChoiceQuestion(
            instructions="Which team should handle this?",
            criteria={"billing": "payments, refunds", "tech": "bugs, outages"},
        ),
    },
)
# register `triage` under a name and list it in the parent agent's tools
```

`answer_format` is a System One provider feature. Passing it to a chat provider raises a clear `ValueError`.

## Writing your own System One model

Implement the 1-method protocol and register it:

```python
class MySystemOneModel:
    async def decide(self, state, *, questions, model, **kwargs):
        ...  # return co.SystemOneResult(answers={...})

co.register_systemone_model("mine", MySystemOneModel())
co.register_provider("mine-loop", co.SystemOneProvider("mine"))
```

`decide()` receives JSON-safe `state` (`{"goal", "history", "current"}`) and the question map, and returns a `SystemOneResult` whose answers are keyed by question name.
