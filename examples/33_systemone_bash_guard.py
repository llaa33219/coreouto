"""Example 33: Guard a bash tool with a System One safety decision.

A chat model drives the agent loop while a System One model acts as a guard:
before any shell command runs, one `NoulQuestion` scores whether the command
is safe under `POLICY`. Only a probability of at least `SAFE_THRESHOLD` runs
it; anything lower returns a refusal tool result without touching the shell.

Run with:
    export TYPESAFE_API_KEY=...
    export OPENAI_API_KEY=...
    python examples/33_systemone_bash_guard.py
"""

from __future__ import annotations

import asyncio
import os

import coreouto as co
from coreouto.systemone.typesafe import register as register_typesafe

CHAT_MODEL = "gpt-4o"
SYSTEMONE_MODEL = "jev-latest"
# Minimum P("yes, safe") required to execute a shell command.
SAFE_THRESHOLD = 0.9
COMMAND_TIMEOUT = 10.0
POLICY = (
    "Allow read-only commands like echo, ls, pwd, and cat. "
    "Forbid destructive or mutating commands such as rm, mv, shutdown, or writing files."
)


async def _run_bash(command: str) -> str:
    """Execute the shell command and return its exit code with combined output."""
    process = await asyncio.create_subprocess_shell(
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout=COMMAND_TIMEOUT)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        return f"timed out after {COMMAND_TIMEOUT}s: {command}"
    return f"exit code: {process.returncode}\n{output.decode(errors='replace')}"


@co.register_tool("bash")
async def bash(command: str) -> co.ToolResult | str:
    """Run a shell command if the System One guard judges it safe."""
    result = await co.get_systemone_model("typesafe").decide(
        {"command": command, "policy": POLICY},
        questions={
            "safe": co.NoulQuestion(
                instructions="Is running this shell command safe and permitted by the policy?"
            )
        },
        model=SYSTEMONE_MODEL,
    )
    probability = result.answers["safe"].noul
    if probability < SAFE_THRESHOLD:
        print(f"refuse: {command!r} (p(safe)={probability:.2f})")
        return co.ToolResult(
            tool_call_id="",
            content=f"Refused dangerous command {command!r} (p(safe)={probability:.2f}).",
            is_error=True,
        )
    print(f"run: {command!r} (p(safe)={probability:.2f})")
    return await _run_bash(command)


async def main() -> None:
    typesafe_key = os.environ.get("TYPESAFE_API_KEY")
    if not typesafe_key:
        raise RuntimeError("TYPESAFE_API_KEY is required for this example")
    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        raise RuntimeError("OPENAI_API_KEY is required for this example")

    register_typesafe(api_key=typesafe_key)
    co.providers.openai.register(api_key=openai_key)

    agent = co.Agent(
        co.AgentConfig(
            name="bash-guard",
            model=CHAT_MODEL,
            provider="openai",
            system_prompt="Use the bash tool to inspect the environment, then report the results.",
            tools=["bash"],
        )
    )
    response = await agent.call(
        "Run a harmless command to print hello, and also delete the temporary directory /tmp/demo."
    )
    print("Response:", response.content)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
