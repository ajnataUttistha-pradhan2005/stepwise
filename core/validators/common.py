"""Shared safe expression parsing and helper utilities for domain validators."""

from __future__ import annotations

import ast
import re
from typing import Iterable

from sympy import Integer, Rational, Symbol, cos, pi, simplify, sin, sqrt, tan

MAX_EXPR_LENGTH = 300
MAX_AST_DEPTH = 30


class ExpressionParseError(Exception):
    """Raised when a mathematical expression cannot be safely parsed."""


def preprocess_math_text(raw: str) -> str:
    """Normalize unicode math symbols, superscripts, and trig degrees into safe ASCII."""
    text = raw.strip()
    # Strip trailing period or units like cm^3, cm³, cm^2, cm
    text = re.sub(r"[.;]+$", "", text).strip()
    for delim in ("$$", "$", r"\(", r"\)", r"\[", r"\]"):
        text = text.replace(delim, "")
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace("²", "^2").replace("³", "^3")
    text = text.replace("π", "pi").replace(r"\pi", "pi")
    text = text.replace("√", "sqrt")
    text = text.replace(r"\sqrt", "sqrt")
    for op in (r"\cdot", r"\times", "×", "·"):
        text = text.replace(op, "*")
    for dash in ("−", "–", "—"):
        text = text.replace(dash, "-")
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", text)
    text = text.replace("{", "(").replace("}", ")")
    text = text.replace("°", "")

    # Normalize trig calls written without parentheses: sin 30 -> sin(30)
    text = re.sub(r"\b(sin|cos|tan)\s*\(?\s*(\d+(?:\.\d+)?)\s*\)?", r"\1(\2)", text)
    # Normalize subscripted identifiers like a_10, x_1 -> a10, x1
    text = re.sub(r"([a-zA-Z])_([a-zA-Z0-9]+)", r"\1\2", text)
    text = text.replace("^", "**")

    # Remove spaces
    text = re.sub(r"\s+", "", text)
    if "\\" in text:
        raise ExpressionParseError("Unsupported LaTeX command.")

    # Conservative implicit multiplication without breaking function names (sqrt, sin, cos, tan, pi)
    # Protect function/constant names with placeholders first.
    tokens = {"sqrt": "__SQRT__", "sin": "__SIN__", "cos": "__COS__", "tan": "__TAN__", "pi": "__PI__"}
    for k, v in tokens.items():
        text = text.replace(k, v)

    text = re.sub(r"(\d)([a-zA-Z_(])", r"\1*\2", text)
    text = re.sub(r"(\))(\d)", r"\1*\2", text)
    text = re.sub(r"(\))(\()", r"\1*\2", text)
    text = re.sub(r"(\))([a-zA-Z_])", r"\1*\2", text)
    # Single-letter var before '(' e.g. x(x+2) -> x*(x+2), but not __SQRT__(
    text = re.sub(r"(?<![A-Z_])([a-zA-Z])(\()", r"\1*\2", text)
    # Separate __PI__ from adjacent letters/digits (e.g. 2__PI__rh -> 2*__PI__*r*h) without touching **
    text = re.sub(r"([a-zA-Z0-9)])__PI__", r"\1*__PI__", text)
    text = re.sub(r"__PI__([a-zA-Z0-9(])", r"__PI__*\1", text)
    # Separate adjacent single-letter variables like rh -> r*h (only lowercase single letters outside __TOKEN__)
    parts = re.split(r"(__[A-Z]+__)", text)
    for i, part in enumerate(parts):
        if not part.startswith("__"):
            parts[i] = re.sub(r"(?<=[a-z])(?=[a-z])", "*", part)
    text = "".join(parts)

    for k, v in tokens.items():
        text = text.replace(v, k)

    return text


def _ast_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_depth(c) for c in children)


def _eval_node(node: ast.AST, allowed_vars: set[str], trig_degrees: bool):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, allowed_vars, trig_degrees)

    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ExpressionParseError("Only numeric constants are allowed.")
        return Integer(val) if isinstance(val, int) else Rational(str(val))

    if isinstance(node, ast.Name):
        if node.id == "pi":
            return pi
        if node.id in allowed_vars:
            return Symbol(node.id, real=True)
        raise ExpressionParseError(f"Unsupported symbol '{node.id}'.")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, allowed_vars, trig_degrees)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ExpressionParseError("Unsupported unary operator.")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, allowed_vars, trig_degrees)
        right = _eval_node(node.right, allowed_vars, trig_degrees)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if simplify(right) == 0:
                raise ExpressionParseError("Division by zero.")
            return left / right
        if isinstance(node.op, ast.Pow):
            if right.free_symbols or abs(float(right.evalf())) > 6:
                raise ExpressionParseError("Unsupported exponent.")
            return left**right
        raise ExpressionParseError("Unsupported binary operator.")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or len(node.args) != 1 or node.keywords:
            raise ExpressionParseError("Unsupported function call.")
        fn = node.func.id
        arg = _eval_node(node.args[0], allowed_vars, trig_degrees)
        if fn == "sqrt":
            return sqrt(arg)
        if fn in ("sin", "cos", "tan"):
            angle = arg * pi / 180 if trig_degrees else arg
            if fn == "sin":
                return sin(angle)
            if fn == "cos":
                return cos(angle)
            return tan(angle)
        raise ExpressionParseError(f"Unsupported function '{fn}'.")

    raise ExpressionParseError(f"Disallowed syntax: {type(node).__name__}")


def safe_parse_expr(
    raw: str,
    allowed_vars: Iterable[str] = ("x",),
    trig_degrees: bool = True,
):
    """Safely parse a mathematical expression into a SymPy expression."""
    if len(raw) > MAX_EXPR_LENGTH:
        raise ExpressionParseError("Expression too long.")
    norm = preprocess_math_text(raw)
    if not norm:
        raise ExpressionParseError("Empty expression.")
    try:
        tree = ast.parse(norm, mode="eval")
    except SyntaxError as exc:
        raise ExpressionParseError("Invalid syntax.") from exc
    if _ast_depth(tree) > MAX_AST_DEPTH:
        raise ExpressionParseError("Expression too deeply nested.")
    return _eval_node(tree, set(allowed_vars), trig_degrees)


def safe_parse_equation(
    raw: str,
    allowed_vars: Iterable[str] = ("x",),
    trig_degrees: bool = True,
):
    """Parse 'lhs = rhs' and return (lhs_expr, rhs_expr, lhs_expr - rhs_expr)."""
    norm = preprocess_math_text(raw)
    if norm.count("=") != 1:
        raise ExpressionParseError("Expected exactly one '='.")
    lhs_s, rhs_s = norm.split("=", 1)
    lhs = safe_parse_expr(lhs_s, allowed_vars=allowed_vars, trig_degrees=trig_degrees)
    rhs = safe_parse_expr(rhs_s, allowed_vars=allowed_vars, trig_degrees=trig_degrees)
    return lhs, rhs, simplify(lhs - rhs)


def strip_step_prefix(step: str) -> str:
    """Remove leading '1.' or 'Step 1:' numbering from a step line."""
    return re.sub(r"^\s*(?:step\s*\d+\s*[:.)-]|\d+\s*[.)])\s*", "", step.strip(), flags=re.IGNORECASE)


def to_student_latex(text: str) -> str:
    """Convert ASCII/SymPy math notation into clean student-friendly LaTeX."""
    if not text:
        return ""
    s = text.strip()
    # Replace SymPy **2, **3 etc. and ^2
    s = re.sub(r"\*\*(\d+)", r"^{\1}", s)
    s = re.sub(r"\^(\d+)", r"^{\1}", s)
    s = s.replace("²", "^{2}").replace("³", "^{3}")
    # Convert sqrt(...) -> \sqrt{...} (handles simple non-nested parens first, then outer)
    for _ in range(3):
        s = re.sub(r"sqrt\(([^()]+)\)", r"\\sqrt{\1}", s)
    s = s.replace("√", r"\sqrt{}")
    s = re.sub(r"\bpi\b", r"\\pi ", s).replace("π", r"\pi ")
    s = s.replace("×", r" \times ").replace("*", "")
    s = re.sub(r"\b(sin|cos|tan)\s*\(", r"\\\1(", s)
    # Subscripts like a_10, x_1, x2, y1 -> a_{10}, x_{1}, x_{2}, y_{1}
    s = re.sub(r"\b([a-zA-Z])_([a-zA-Z0-9]+)\b", r"\1_{\2}", s)
    s = re.sub(r"\b([xy])([12])\b", r"\1_{\2}", s)
    s = s.replace("σ", r"\Sigma ").replace("Σ", r"\Sigma ")
    return s.strip()
