"""
core/agent.py

A small, from-scratch agent loop (ReAct-style: Reason -> Act -> Observe,
repeat) built directly on the Groq chat-completions API's native tool-calling
feature -- no LangChain / LlamaIndex / AutoGen. It's intentionally written by
hand so the full orchestration logic is visible in ~100 lines:

    1. Send the conversation + tool schemas to the LLM.
    2. If the LLM asks to call a tool, execute it locally and feed the
       result back in as a "tool" message.
    3. Repeat until the LLM responds with a plain final answer, or a
       max-step budget is hit (guards against infinite tool-call loops).

Every step is recorded in `Agent.trace` so a run can be inspected or logged
after the fact -- useful for debugging and for demonstrating what the agent
actually did.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

from groq import Groq

from core.tools import ToolRegistry

DEFAULT_MODEL = "llama-3.3-70b-versatile"


@dataclass
class AgentResult:
    final_answer: str
    steps_used: int
    trace: list[dict[str, Any]] = field(default_factory=list)
    hit_step_limit: bool = False


class Agent:
    def __init__(
        self,
        tools: ToolRegistry,
        system_prompt: str,
        model: str = DEFAULT_MODEL,
        max_steps: int = 8,
        temperature: float = 0.2,
        verbose: bool = True,
        client: Any = None,
    ):
        self.tools = tools
        self.system_prompt = system_prompt
        self.model = model
        self.max_steps = max_steps
        self.temperature = temperature
        self.verbose = verbose
        # `client` is injectable so tests can pass a fake Groq client instead
        # of hitting the network / requiring an API key.
        self.client = client or Groq(api_key=os.environ["GROQ_API_KEY"])

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def run(self, task: str) -> AgentResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        trace: list[dict[str, Any]] = []

        for step in range(1, self.max_steps + 1):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=self.tools.schemas(),
                tool_choice="auto",
                temperature=self.temperature,
            )
            message = response.choices[0].message

            tool_calls = getattr(message, "tool_calls", None) or []

            # Re-serialize the assistant turn as a plain dict so this loop
            # works the same whether `client` is the real Groq SDK or a
            # lightweight mock used in tests.
            assistant_turn: dict[str, Any] = {
                "role": "assistant",
                "content": message.content or "",
            }
            if tool_calls:
                assistant_turn["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ]
            messages.append(assistant_turn)

            if not tool_calls:
                # No tool call requested -> the LLM is giving its final answer.
                trace.append({"step": step, "type": "final_answer", "content": message.content})
                self._log(f"[step {step}] final answer")
                return AgentResult(final_answer=message.content or "", steps_used=step, trace=trace)

            for tc in tool_calls:
                name = tc.function.name
                raw_args = tc.function.arguments
                try:
                    parsed_args = json.loads(raw_args) if raw_args else {}
                except json.JSONDecodeError:
                    parsed_args = {}

                result = self.tools.execute(name, parsed_args)

                trace.append({"step": step, "type": "tool_call", "tool": name, "args": parsed_args, "result": result})
                self._log(f"[step {step}] -> {name}({parsed_args})")
                preview = result if len(result) <= 300 else result[:300] + "...(truncated)"
                self._log(f"           {preview}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": name,
                        "content": result,
                    }
                )
            # loop continues: the tool results go back to the LLM next iteration

        trace.append({"step": self.max_steps, "type": "step_limit_reached"})
        self._log(f"[stopped] hit max_steps={self.max_steps} without a final answer")
        return AgentResult(
            final_answer="(Agent stopped: reached max_steps without producing a final answer.)",
            steps_used=self.max_steps,
            trace=trace,
            hit_step_limit=True,
        )
