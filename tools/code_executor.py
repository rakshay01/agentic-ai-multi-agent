"""
tools/code_executor.py

Executes short Python snippets in an isolated subprocess so the coding agent
can run code it just wrote and observe the real output/errors -- this is
what lets it self-correct across steps instead of guessing blindly.

Notes on the sandboxing here (be upfront about the limits):
  - Runs as a separate `python3` subprocess with a hard wall-clock timeout.
  - Working directory is pinned to workspace/code/ so file writes land in
    the sandbox, not the project root.
  - This is a *demo-grade* sandbox (process isolation + timeout), not a
    security boundary suitable for running untrusted code from strangers.
    For that you'd want a container / gVisor / firecracker-style sandbox.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from core.tools import Tool

CODE_DIR = (Path(__file__).resolve().parent.parent / "workspace" / "code").resolve()
CODE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TIMEOUT_SECONDS = 10


def execute_python(code: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> str:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(CODE_DIR),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Error: execution timed out after {timeout}s"
    except Exception as e:
        return f"Error: failed to launch subprocess: {e}"

    parts = []
    if proc.stdout:
        parts.append(f"stdout:\n{proc.stdout.strip()}")
    if proc.stderr:
        parts.append(f"stderr:\n{proc.stderr.strip()}")
    parts.append(f"exit_code: {proc.returncode}")
    return "\n".join(parts)


execute_python_tool = Tool(
    name="execute_python",
    description=(
        "Run a Python code snippet in an isolated subprocess and return its stdout, stderr, and exit code. "
        "Use this to test code you've written before giving a final answer."
    ),
    parameters={
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "The Python source code to execute."},
            "timeout": {"type": "integer", "description": f"Max seconds to allow (default {DEFAULT_TIMEOUT_SECONDS})."},
        },
        "required": ["code"],
    },
    function=execute_python,
)
