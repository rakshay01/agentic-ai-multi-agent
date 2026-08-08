"""
apps/coding_agent.py

Application 2: Coding Agent

Given a programming task, the agent writes Python code, actually *executes*
it via the execute_python tool, reads the real stdout/stderr, and -- if it
failed or the output looks wrong -- rewrites and re-runs, autonomously,
until it either succeeds or exhausts its step budget. This is the clearest
demo of "autonomous multi-step task execution": each iteration is a genuine
observe-then-decide loop grounded in real execution output, not the model
just guessing once.

Usage:
    export GROQ_API_KEY=...
    python -m apps.coding_agent "Write a function that returns the nth Fibonacci number, then test it for n=10 and n=20"
"""

from __future__ import annotations

import sys

from core.agent import Agent
from core.tools import ToolRegistry
from tools.code_executor import execute_python_tool
from tools.file_ops import read_file_tool, write_file_tool

SYSTEM_PROMPT = """You are an autonomous coding agent.

Given a programming task, you must:
1. Write Python code that solves it.
2. Run the code with the execute_python tool BEFORE giving a final answer.
   Never claim code works without having actually executed it.
3. If it errors, or the output doesn't look correct for the task, fix the
   code and run it again. Keep iterating (a few times if needed) until it
   works.
4. Once it works, save the final version to 'code/solution.py' with
   write_file, and give a final answer that includes: what the solution
   does, the file it was saved to, and the verified output you observed.

If after several attempts you still can't get it working, say so honestly
in your final answer along with what you tried and what's failing -- do not
pretend it succeeded.
"""


def build_agent(verbose: bool = True) -> Agent:
    tools = ToolRegistry([execute_python_tool, write_file_tool, read_file_tool])
    return Agent(tools=tools, system_prompt=SYSTEM_PROMPT, max_steps=10, verbose=verbose)


def run(task: str, verbose: bool = True):
    agent = build_agent(verbose=verbose)
    result = agent.run(task)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m apps.coding_agent "<your coding task>"')
        sys.exit(1)
    task = " ".join(sys.argv[1:])
    result = run(task)
    print("\n=== FINAL ANSWER ===")
    print(result.final_answer)
    print(f"\n({result.steps_used} step(s) used)")
