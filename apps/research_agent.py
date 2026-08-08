"""
apps/research_agent.py

Application 1: Research Agent

Given a research question, the agent autonomously decides how many searches
to run, what to search for, how to reconcile conflicting sources, and when
it has "enough" to write a synthesized report -- then saves that report to
workspace/reports/. No fixed pipeline; the step count and search queries are
chosen by the model at run time, which is the "autonomous multi-step task
execution" part of the resume line this repo backs up.

Usage:
    export GROQ_API_KEY=...
    python -m apps.research_agent "How is small modular nuclear reactor tech progressing in 2026?"
"""

from __future__ import annotations

import sys

from core.agent import Agent
from core.tools import ToolRegistry
from tools.file_ops import write_file_tool
from tools.web_search import web_search_tool

SYSTEM_PROMPT = """You are a careful research assistant agent.

Given a research question, you must:
1. Decide what to search for. You may run multiple searches (rephrasing or
   narrowing the query) if the first results are thin, outdated, or
   contradictory. Aim for 2-4 searches for a typical question.
2. Cross-check claims across sources where possible. Note disagreements
   between sources instead of silently picking one.
3. Once you have enough information, write a well-structured Markdown report
   using the write_file tool, saved to 'reports/<short-slug>.md'. Structure:
   a title, a short summary, then sections with findings, and a "Sources"
   section listing the URLs you used.
4. After saving the report, give a final answer to the user: 2-4 sentences
   summarizing the key finding and the exact file path you saved to.

Be honest about uncertainty. Do not fabricate sources or statistics -- only
cite things that actually appeared in your search results.
"""


def build_agent(verbose: bool = True) -> Agent:
    tools = ToolRegistry([web_search_tool, write_file_tool])
    return Agent(tools=tools, system_prompt=SYSTEM_PROMPT, verbose=verbose)


def run(question: str, verbose: bool = True):
    agent = build_agent(verbose=verbose)
    result = agent.run(question)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m apps.research_agent "<your research question>"')
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    result = run(question)
    print("\n=== FINAL ANSWER ===")
    print(result.final_answer)
    print(f"\n({result.steps_used} step(s) used)")
