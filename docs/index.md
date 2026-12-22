# coreouto

A minimal, extensible Python agent library. An agent is called with a message, runs an internal loop where it can use tools, and returns its response when the model produces a response with text content and no tool calls — that response's text becomes the final answer. Unrecoverable provider terminations (token cap, refusal, content filter, server failure) also end the loop. Everything else is an opt-in extension.

```python
import coreouto as co

@co.register_tool("search")
def search(query: str) -> str:
    """Search the web."""
    return f"Results for {query}"

co.providers.openai.register(api_key="...")

preset = co.register_agent_preset(
    "researcher", model="gpt-6.3-astra", provider="openai",
    system_prompt="You are a research assistant.",
    tools=["search"],
)
# response = await co.Agent(preset.to_config()).call("What's new in fusion energy?")
```

## Install

```bash
pip install coreouto
# with provider extras
pip install coreouto[openai]
pip install coreouto[anthropic]
pip install coreouto[google]
pip install coreouto[all]
```

## The five philosophies

**Minimalism.** coreouto implements only what an agent system needs to function. There is one loop, one termination rule (a response with text content and no tool calls ends the loop; the assistant text is the final answer), and the data structures that flow through it. If a feature can live outside the library, it does. The core stays small so you can read the whole thing in an afternoon.

**Extensibility.** Providers, tools, presets, and hooks are all open for extension. You can swap the LLM backend, add custom tools, define agent presets, and inject behavior at every stage of the loop. Nothing is locked down.

**Explicitness.** You declare what you want. No hidden auto-features, no magic wiring. If a tool is available to an agent, you listed it. If a hook runs, you registered it. The system does what you tell it and nothing more.

**Fragmentation.** Features are broken into independent pieces. Changing your provider doesn't break your tools. Adding a hook doesn't touch your presets. Each concern lives in its own module and can be understood, tested, and replaced on its own.

**Conciseness.** Code using coreouto should be short and obvious. Five lines to set up an agent. One line to call it. No boilerplate, no ceremony, no configuration files. If you can say it in fewer words, do.

## Documentation

- [Quickstart](quickstart.md) -- end-to-end setup, from install to first call
- [Agent](agent.md) -- the `Agent` class, `call()`, `call_sync()`, `Response`
- [Providers](providers.md) -- built-in providers, custom providers, the 3-method protocol
- [Tools](tools.md) -- `@register_tool`, type hints to JSON Schema, class-based tools
- [Presets](presets.md) -- named agent configurations, `register_agent_preset`, `to_config()`
- [Hooks](hooks.md) -- the 16 hook events, ordering, contrib hooks, writing your own
- [Multi-agent](multi-agent.md) -- `agent_as_tool`, delegation patterns, message isolation
- [System One models](systemone.md) -- System One-driven loops, `SystemOneProvider`, `answer_format`
- [System prompts](prompts.md) -- the default system prompt, writing your own, provider interaction
- [Philosophy](philosophy.md) -- deep dive on the five principles and what's intentionally absent

## License

MIT
