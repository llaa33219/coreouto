> **This repository is a mirror.**
> The original repository is [llaa33219/coreouto on GitLab](https://gitlab.com/llaa33219/coreouto).
> Issues, pull requests, and releases are handled there. This copy is synchronised from GitLab automatically, and anything pushed here is overwritten.

<p align="center">
  <img src="./logo.svg" alt="coreouto" width="800">
</p>

# coreouto

**A minimal, extensible agent library for Python.**

Built on five philosophies: **minimalism, extensibility, explicitness, fragmentation, conciseness.**

The whole library reduces to one idea: an agent is called with a message, runs an internal loop, and returns its response when the model produces a response with text content and no tool calls — that response's text becomes the final answer. Unrecoverable provider terminations (token cap, refusal, content filter, server-side failure) also end the loop. Everything else — providers, tools, presets, hooks, multi-agent — is an opt-in extension.

```python
import os

import coreouto as co
from coreouto.providers.openai import OpenAIProvider

@co.register_tool("search")
def search(query: str) -> str:
    """Search the web for `query`."""
    return f"<results for {query}>"

co.register_provider("minimax", OpenAIProvider(
    api_key=os.environ["MINIMAX_API_KEY"],
    base_url="https://api.minimax.io/v1",
))

preset = co.register_agent_preset(
    "researcher", model="MiniMax-M4", provider="minimax",
    system_prompt="You are a research assistant.",
    tools=["search"],
)
response = co.Agent(preset.to_config()).call_sync("Find me recent news about fusion energy.")
print(response.content)
```

## Install

```bash
pip install coreouto
# with providers
pip install coreouto[openai]
pip install coreouto[anthropic]
pip install coreouto[google]
pip install coreouto[typesafe]
pip install coreouto[all]
```

## Documentation

See [`docs/`](./docs/) for the full documentation set:

- [Philosophy](./docs/philosophy.md) — the five principles
- [Quickstart](./docs/quickstart.md)
- [Agent](./docs/agent.md)
- [Providers](./docs/providers.md)
- [Tools](./docs/tools.md)
- [Presets](./docs/presets.md)
- [Hooks](./docs/hooks.md)
- [Multi-agent](./docs/multi-agent.md)
- [System One models](./docs/systemone.md) — loops driven by typed selections, not text
- [System prompts](./docs/prompts.md) — the default prompt and how to write your own

## License

Apache 2.0 — see [LICENSE](./LICENSE).
