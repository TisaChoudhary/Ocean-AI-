"""Safe AST-based Calculator Tool (no unrestricted eval)."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Dict

from tools.base import ToolDefinition

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent magnitude exceeds safe limit (100).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero is not allowed.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        if fn_name not in _SAFE_FUNCS or node.keywords:
            raise ValueError(f"Function '{fn_name}' is not permitted.")
        args = [_eval_node(arg) for arg in node.args]
        return float(_SAFE_FUNCS[fn_name](*args))
    raise ValueError(f"Unsupported arithmetic syntax: {type(node).__name__}")


def execute_calculator(
    args: Dict[str, Any], context: Dict[str, Any]
) -> Dict[str, Any]:
    expr = str(args.get("expression", "")).strip()
    precision = int(args.get("precision", 4))
    precision = max(0, min(8, precision))
    if not expr:
        return {"ok": False, "error": "Missing required 'expression' argument."}
    if len(expr) > 200:
        return {"ok": False, "error": "Expression exceeds maximum length (200 chars)."}

    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree)
        rounded = round(value, precision)
        if rounded == int(rounded):
            display = int(rounded) if precision == 0 else rounded
        else:
            display = rounded
        return {
            "ok": True,
            "expression": expr,
            "result": display,
            "precision": precision,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Calculation failed: {exc}"}


CALCULATOR_TOOL = ToolDefinition(
    name="calculator",
    description="Safely evaluates mathematical expressions (+, -, *, /, **, %, round, min, max, abs, sqrt).",
    category="computation",
    input_schema={
        "type": "object",
        "required": ["expression"],
        "properties": {
            "expression": {"type": "string", "description": "Arithmetic expression e.g. '(16766.4 / 20958) * 100'"},
            "precision": {"type": "integer", "default": 4, "description": "Decimal places (0-8)"},
        },
    },
    output_schema={
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "expression": {"type": "string"},
            "result": {"type": "number"},
            "error": {"type": "string"},
        },
    },
    execute_fn=execute_calculator,
    sample_args={"expression": "(16766.40 / 20958.00) * 100", "precision": 2},
)
