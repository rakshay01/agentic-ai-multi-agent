"""
tests/test_agent.py

Tests the orchestration logic in core/agent.py and core/tools.py using a
fake Groq client that returns scripted responses. This deliberately does
NOT hit the network or require GROQ_API_KEY, so it can run in CI or on a
machine with no key configured -- it's testing the *agent loop*, not the
LLM's intelligence.

Run with:
    python -m pytest tests/ -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.agent import Agent  # noqa: E402
from core.tools import Tool, ToolRegistry  # noqa: E402


def _msg(content: str | None = None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _tool_call(id_: str, name: str, arguments: dict):
    return SimpleNamespace(
        id=id_,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


class FakeGroqClient:
    """Returns a pre-scripted sequence of responses, one per call."""

    def __init__(self, scripted_messages: list):
        self._script = list(scripted_messages)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = self._script.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_echo_tool(log: list):
    def _fn(text: str) -> str:
        log.append(text)
        return f"echoed: {text}"

    return Tool(
        name="echo",
        description="Echoes back the given text.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        function=_fn,
    )


def test_agent_returns_final_answer_with_no_tool_calls():
    client = FakeGroqClient([_msg(content="The answer is 42.")])
    agent = Agent(tools=ToolRegistry(), system_prompt="sys", client=client, verbose=False)

    result = agent.run("what is the answer?")

    assert result.final_answer == "The answer is 42."
    assert result.steps_used == 1
    assert result.hit_step_limit is False
    assert len(client.calls) == 1


def test_agent_executes_tool_call_then_returns_final_answer():
    log: list = []
    tool = make_echo_tool(log)
    scripted = [
        _msg(tool_calls=[_tool_call("call_1", "echo", {"text": "hello"})]),
        _msg(content="Done, I echoed hello."),
    ]
    client = FakeGroqClient(scripted)
    agent = Agent(tools=ToolRegistry([tool]), system_prompt="sys", client=client, verbose=False)

    result = agent.run("please echo 'hello'")

    assert log == ["hello"]  # tool was actually invoked with parsed args
    assert result.final_answer == "Done, I echoed hello."
    assert result.steps_used == 2
    # tool call + tool result should be present in the trace
    tool_steps = [t for t in result.trace if t["type"] == "tool_call"]
    assert len(tool_steps) == 1
    assert tool_steps[0]["result"] == "echoed: hello"


def test_agent_handles_multiple_sequential_tool_calls():
    log: list = []
    tool = make_echo_tool(log)
    scripted = [
        _msg(tool_calls=[_tool_call("call_1", "echo", {"text": "a"})]),
        _msg(tool_calls=[_tool_call("call_2", "echo", {"text": "b"})]),
        _msg(content="finished after two steps"),
    ]
    client = FakeGroqClient(scripted)
    agent = Agent(tools=ToolRegistry([tool]), system_prompt="sys", client=client, verbose=False)

    result = agent.run("do two things")

    assert log == ["a", "b"]
    assert result.steps_used == 3
    assert result.final_answer == "finished after two steps"


def test_agent_stops_at_max_steps_if_llm_never_finishes():
    tool = make_echo_tool([])
    # Always returns a tool call, never a final answer.
    scripted = [_msg(tool_calls=[_tool_call(f"c{i}", "echo", {"text": str(i)})]) for i in range(10)]
    client = FakeGroqClient(scripted)
    agent = Agent(tools=ToolRegistry([tool]), system_prompt="sys", client=client, verbose=False, max_steps=3)

    result = agent.run("loop forever")

    assert result.hit_step_limit is True
    assert result.steps_used == 3
    assert len(client.calls) == 3


def test_registry_reports_unknown_tool_gracefully():
    registry = ToolRegistry()
    result = registry.execute("does_not_exist", {})
    assert "unknown tool" in result.lower()


def test_registry_reports_tool_exception_gracefully():
    def boom():
        raise RuntimeError("kaboom")

    registry = ToolRegistry([Tool(name="boom", description="d", parameters={"type": "object", "properties": {}}, function=boom)])
    result = registry.execute("boom", {})
    assert "kaboom" in result


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
