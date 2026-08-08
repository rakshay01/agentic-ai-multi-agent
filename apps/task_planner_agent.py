"""
apps/task_planner_agent.py

Application 3: Task Planner Agent

This is the clearest "LLM orchestration" demo of the three apps: instead of
one agent looping on tools, this coordinates three distinct LLM roles:

    1. PLANNER   - one LLM call that decomposes a broad goal into an
                   ordered list of concrete subtasks (structured JSON output).
    2. EXECUTOR  - for each subtask, a fresh tool-using Agent (the same
                   core.agent.Agent used by the other two apps) runs
                   autonomously until that subtask is done.
    3. SYNTHESIZER - one final LLM call that reads all subtask results and
                   writes a coherent report addressing the original goal.

This mirrors how you'd actually structure a non-trivial agentic system:
planning and synthesis are cheap, deterministic-ish LLM calls, while the
expensive autonomous tool-use loop is scoped down to one subtask at a time
(smaller context, fewer steps, less chance of the agent wandering).

Usage:
    export GROQ_API_KEY=...
    python -m apps.task_planner_agent "Compare three budget-friendly cities to live in for a remote software engineer, and estimate monthly costs"
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field

from groq import Groq

from core.agent import DEFAULT_MODEL, Agent
from core.tools import ToolRegistry
from tools.calculator import calculator_tool
from tools.file_ops import list_files_tool, read_file_tool, write_file_tool
from tools.web_search import web_search_tool

PLANNER_PROMPT = """You are a planning assistant. Break the user's goal down into
2-5 concrete, independently-executable subtasks that, together, fully address the goal.

Respond with ONLY a JSON object of the form:
{"subtasks": ["first subtask", "second subtask", ...]}

Keep each subtask a single, self-contained instruction (it will be handed to
a separate agent with no other context but this instruction)."""

SUBTASK_SYSTEM_PROMPT = """You are a focused agent completing ONE subtask that is part
of a larger goal. Use the available tools (web_search, calculate, read_file,
write_file, list_files) as needed. When you have the answer, give a concise
final answer -- you do not need to write a full report, just answer the
subtask clearly; the results from all subtasks will be combined later."""

SYNTHESIZER_PROMPT = """You are a synthesis assistant. You will be given an overall
goal and the results of several subtasks that were executed to address it.
Write a clear, well-organized final report (Markdown) that directly answers
the original goal, drawing on all the subtask results. Note any gaps or
disagreements between subtask results rather than glossing over them."""


@dataclass
class TaskPlannerResult:
    goal: str
    subtasks: list[str]
    subtask_results: list[tuple[str, str]] = field(default_factory=list)
    final_report: str = ""
    total_agent_steps: int = 0
    report_path: str | None = None


def _client() -> Groq:
    return Groq(api_key=os.environ["GROQ_API_KEY"])


def plan_subtasks(client: Groq, model: str, goal: str, verbose: bool = True) -> list[str]:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": goal},
        ],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content or "{}"
    try:
        data = json.loads(content)
        subtasks = [str(s).strip() for s in data.get("subtasks", []) if str(s).strip()]
    except json.JSONDecodeError:
        subtasks = []

    if not subtasks:
        subtasks = [goal]  # fall back to treating the whole goal as one subtask

    if verbose:
        print(f"[planner] decomposed into {len(subtasks)} subtask(s):")
        for i, s in enumerate(subtasks, 1):
            print(f"  {i}. {s}")
    return subtasks


def synthesize_report(
    client: Groq, model: str, goal: str, subtask_results: list[tuple[str, str]], verbose: bool = True
) -> str:
    transcript = "\n\n".join(f"### Subtask: {st}\nResult: {res}" for st, res in subtask_results)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYNTHESIZER_PROMPT},
            {"role": "user", "content": f"Overall goal: {goal}\n\n{transcript}"},
        ],
        temperature=0.2,
    )
    report = response.choices[0].message.content or ""
    if verbose:
        print("[synthesizer] final report written")
    return report


def run(goal: str, model: str = DEFAULT_MODEL, verbose: bool = True, client: Groq | None = None) -> TaskPlannerResult:
    client = client or _client()

    subtasks = plan_subtasks(client, model, goal, verbose=verbose)

    tools = ToolRegistry([web_search_tool, calculator_tool, read_file_tool, write_file_tool, list_files_tool])
    subtask_results: list[tuple[str, str]] = []
    total_steps = 0

    for i, subtask in enumerate(subtasks, 1):
        if verbose:
            print(f"\n--- executing subtask {i}/{len(subtasks)}: {subtask} ---")
        agent = Agent(
            tools=tools,
            system_prompt=SUBTASK_SYSTEM_PROMPT,
            model=model,
            max_steps=6,
            verbose=verbose,
            client=client,
        )
        result = agent.run(subtask)
        subtask_results.append((subtask, result.final_answer))
        total_steps += result.steps_used

    if verbose:
        print("\n--- synthesizing final report ---")
    final_report = synthesize_report(client, model, goal, subtask_results, verbose=verbose)

    report_path = None
    save_result = write_file_tool.function(path="reports/task_plan_report.md", content=final_report)
    if not save_result.lower().startswith("error"):
        report_path = "workspace/reports/task_plan_report.md"

    return TaskPlannerResult(
        goal=goal,
        subtasks=subtasks,
        subtask_results=subtask_results,
        final_report=final_report,
        total_agent_steps=total_steps,
        report_path=report_path,
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m apps.task_planner_agent "<your broad goal>"')
        sys.exit(1)
    goal = " ".join(sys.argv[1:])
    result = run(goal)
    print("\n=== FINAL REPORT ===")
    print(result.final_report)
    print(f"\n(saved to {result.report_path}, {result.total_agent_steps} total agent step(s) across {len(result.subtasks)} subtasks)")
