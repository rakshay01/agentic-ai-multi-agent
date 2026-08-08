#!/usr/bin/env python3
"""
main.py

Unified CLI for the three agentic apps in this repo.

Examples:
    python main.py research "What are the tradeoffs of RAG vs long-context LLMs in 2026?"
    python main.py code "Write a function that checks if a string is a palindrome, ignoring punctuation/case, and test it on 3 examples"
    python main.py plan "Compare Postgres, MySQL, and SQLite for a small startup's first production database"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def load_dotenv(dotenv_path: str = ".env") -> None:
    path = Path(dotenv_path)
    if not path.is_file():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key and key not in os.environ:
            os.environ[key] = value


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run one of the agentic AI apps in this repo.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_research = subparsers.add_parser("research", help="Autonomous web research agent -> Markdown report")
    p_research.add_argument("question", help="The research question")

    p_code = subparsers.add_parser("code", help="Coding agent: writes, runs, and self-corrects code")
    p_code.add_argument("task", help="The coding task")

    p_plan = subparsers.add_parser("plan", help="Plan -> Execute -> Synthesize multi-agent orchestration")
    p_plan.add_argument("goal", help="The broad goal to decompose and solve")

    p_quiet = argparse.ArgumentParser(add_help=False)
    for sub in (p_research, p_code, p_plan):
        sub.add_argument("--quiet", action="store_true", help="Suppress step-by-step trace output")

    args = parser.parse_args()

    if "GROQ_API_KEY" not in os.environ:
        print("Error: GROQ_API_KEY is not set. Get a free key at https://console.groq.com and run:")
        print("    $env:GROQ_API_KEY = \"your_key_here\"")
        print("Or create a .env file in the project root with: GROQ_API_KEY=your_key_here")
        sys.exit(1)

    verbose = not getattr(args, "quiet", False)

    if args.command == "research":
        from apps.research_agent import run

        result = run(args.question, verbose=verbose)
        print("\n=== FINAL ANSWER ===")
        print(result.final_answer)

    elif args.command == "code":
        from apps.coding_agent import run

        result = run(args.task, verbose=verbose)
        print("\n=== FINAL ANSWER ===")
        print(result.final_answer)

    elif args.command == "plan":
        from apps.task_planner_agent import run

        result = run(args.goal, verbose=verbose)
        print("\n=== FINAL REPORT ===")
        print(result.final_report)
        print(f"\n(saved to {result.report_path})")


if __name__ == "__main__":
    main()
