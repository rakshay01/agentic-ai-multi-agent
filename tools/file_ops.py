"""
tools/file_ops.py

File read/write/list tools, sandboxed to a single `workspace/` directory so
an agent can never read or write files outside of it (no path traversal via
'..', no absolute paths escaping the sandbox).
"""

from __future__ import annotations

import os
from pathlib import Path

from core.tools import Tool

WORKSPACE_ROOT = (Path(__file__).resolve().parent.parent / "workspace").resolve()
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)


def _resolve_safe(relative_path: str) -> Path:
    """Resolve a user/model-supplied relative path against WORKSPACE_ROOT,
    raising if it would escape the sandbox."""
    candidate = (WORKSPACE_ROOT / relative_path).resolve()
    if WORKSPACE_ROOT not in candidate.parents and candidate != WORKSPACE_ROOT:
        raise ValueError(f"path '{relative_path}' escapes the workspace sandbox")
    return candidate


def write_file(path: str, content: str) -> str:
    try:
        target = _resolve_safe(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to workspace/{path}"
    except Exception as e:
        return f"Error writing file: {e}"


def read_file(path: str) -> str:
    try:
        target = _resolve_safe(path)
        if not target.exists():
            return f"Error: workspace/{path} does not exist"
        return target.read_text(encoding="utf-8")
    except Exception as e:
        return f"Error reading file: {e}"


def list_files(directory: str = ".") -> str:
    try:
        target = _resolve_safe(directory)
        if not target.exists():
            return f"Error: workspace/{directory} does not exist"
        entries = sorted(os.listdir(target))
        if not entries:
            return f"(workspace/{directory} is empty)"
        return "\n".join(entries)
    except Exception as e:
        return f"Error listing directory: {e}"


write_file_tool = Tool(
    name="write_file",
    description="Write text content to a file inside the sandboxed workspace directory. Creates parent folders as needed.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path inside the workspace, e.g. 'reports/summary.md'"},
            "content": {"type": "string", "description": "The full text content to write."},
        },
        "required": ["path", "content"],
    },
    function=write_file,
)

read_file_tool = Tool(
    name="read_file",
    description="Read and return the text content of a file inside the sandboxed workspace directory.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path inside the workspace, e.g. 'code/solution.py'"},
        },
        "required": ["path"],
    },
    function=read_file,
)

list_files_tool = Tool(
    name="list_files",
    description="List files in a directory inside the sandboxed workspace (default: workspace root).",
    parameters={
        "type": "object",
        "properties": {
            "directory": {"type": "string", "description": "Relative directory inside the workspace. Defaults to '.'"},
        },
        "required": [],
    },
    function=list_files,
)
