"""
tools/calculator.py

A calculator tool that evaluates arithmetic expressions *safely*: it parses
the expression into an AST and only allows a whitelist of numeric operators,
instead of calling Python's `eval()` on model-controlled input.
"""

from __future__ import annotations

import ast
import operator

from core.tools import Tool

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"unsupported constant: {node.value!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Safely evaluate a numeric expression like '(12.5 * 4) / 2 - 3'."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        return str(result)
    except Exception as e:
        return f"Error: could not evaluate '{expression}': {e}"


calculator_tool = Tool(
    name="calculate",
    description=(
        "Evaluate a numeric arithmetic expression (supports + - * / // % ** and parentheses). "
        "Use this for any exact math instead of doing arithmetic yourself."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A numeric expression, e.g. '(120000 * 0.075) / 12'",
            },
        },
        "required": ["expression"],
    },
    function=calculate,
)
