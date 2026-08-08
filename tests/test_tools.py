"""
tests/test_tools.py

Tests the individual tool implementations directly (no LLM involved).
Run with: python -m pytest tests/ -v
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.calculator import calculate  # noqa: E402
from tools.code_executor import execute_python  # noqa: E402
from tools.file_ops import _resolve_safe, list_files, read_file, write_file  # noqa: E402


def test_calculate_basic_arithmetic():
    assert calculate("2 + 2") == "4"
    assert calculate("(12.5 * 4) / 2 - 3") == "22.0"
    assert calculate("2 ** 10") == "1024"


def test_calculate_rejects_unsafe_input():
    result = calculate("__import__('os').system('echo pwned')")
    assert result.startswith("Error")


def test_file_roundtrip_write_then_read():
    write_result = write_file("tests_tmp/hello.txt", "hello world")
    assert "Wrote" in write_result
    assert read_file("tests_tmp/hello.txt") == "hello world"
    assert "hello.txt" in list_files("tests_tmp")


def test_file_read_missing_file_is_graceful():
    result = read_file("tests_tmp/does_not_exist.txt")
    assert result.startswith("Error")


def test_file_sandbox_blocks_path_traversal():
    try:
        _resolve_safe("../../etc/passwd")
        assert False, "expected a ValueError for path traversal"
    except ValueError:
        pass


def test_execute_python_captures_stdout():
    result = execute_python("print('hi from sandbox')")
    assert "hi from sandbox" in result
    assert "exit_code: 0" in result


def test_execute_python_captures_errors():
    result = execute_python("raise ValueError('boom')")
    assert "boom" in result
    assert "exit_code: 1" in result


def test_execute_python_times_out():
    result = execute_python("import time; time.sleep(5)", timeout=1)
    assert "timed out" in result.lower()
