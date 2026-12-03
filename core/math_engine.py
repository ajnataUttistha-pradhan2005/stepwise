"""Safe symbolic parser and first-error diagnosis engine for STEPWISE."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from sympy import FiniteSet, Integer, Poly, PolynomialError, Rational, S, Symbol, simplify, solveset

from core.models import CorrectionResult, Diagnosis, StepCheck

MAX_LINE_LENGTH = 250
MAX_AST_DEPTH = 25
MAX_EXPONENT = 5


class SafeParseError(Exception):
    """Raised when an equation line cannot be safely parsed."""


class UnsupportedMathError(Exception):
    """Raised when an equation is outside the supported linear-equation scope."""


@dataclass
class ParsedEquation:
    """Validated linear equation and its real solution set."""

    original_text: str
    normalized_text: str
    lhs: object
    rhs: object
    solution_set: object
    solution_display: str


def normalize_equation_text(raw: str) -> str:
    """Normalize narrow LaTeX and typographic math syntax into ASCII equation text."""
    text = raw.strip()
    if not text:
        return ""

    # Strip common math delimiters.
    for delim in ("$$", "$", r"\(", r"\)", r"\[", r"\]"):
        text = text.replace(delim, "")

    # Strip \left and \right sizing commands.
    text = text.replace(r"\left", "").replace(r"\right", "")

    # Normalize operators and unicode dashes.
    for op in (r"\cdot", r"\times", "×", "·"):
        text = text.replace(op, "*")
    for dash in ("−", "–", "—"):
        text = text.replace(dash, "-")

    # Convert simple \frac{a}{b} -> ((a)/(b)) when non-nested.
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", text)

    # Convert simple braces to parentheses.
    text = text.replace("{", "(").replace("}", ")")

    # Convert caret exponent to Python power operator.
    text = text.replace("^", "**")

    # Remove all whitespace before implicit-multiplication normalization.
    text = re.sub(r"\s+", "", text)

    # Reject any remaining backslash commands (unknown LaTeX).
    if "\\" in text:
        raise SafeParseError("Contains unsupported LaTeX command.")

    # Conservative implicit multiplication:
    # 3x -> 3*x, 2(x+1) -> 2*(x+1)
    text = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", text)
    # x2 -> x*2, (x+1)2 -> (x+1)*2
    text = re.sub(r"([a-zA-Z)])(\d)", r"\1*\2", text)
    # )( -> )*(
    text = re.sub(r"(\))(\()", r"\1*\2", text)
    # x( -> x*(
    text = re.sub(r"([a-zA-Z])(\()", r"\1*\2", text)
    # )x -> )*x
    text = re.sub(r"(\))([a-zA-Z])", r"\1*\2", text)

    return text


def _ast_depth(node: ast.AST) -> int:
    """Compute maximum depth of an AST."""
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_depth(child) for child in children)


def _eval_ast_to_sympy(node: ast.AST, allowed_var: str, sym_var: Symbol):
    """Recursively convert an approved AST node into a SymPy expression."""
    if isinstance(node, ast.Expression):
        return _eval_ast_to_sympy(node.body, allowed_var, sym_var)

    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise SafeParseError("Only numeric constants are allowed.")
        if isinstance(val, int):
            return Integer(val)
        return Rational(str(val))

    if isinstance(node, ast.Name):
        if node.id == allowed_var:
            return sym_var
        if len(node.id) == 1 and node.id.isalpha():
            raise UnsupportedMathError(
                f"Only one variable ('{allowed_var}') is supported; found '{node.id}'."
            )
        raise SafeParseError(f"Unsupported identifier '{node.id}'.")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_to_sympy(node.operand, allowed_var, sym_var)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise SafeParseError("Unsupported unary operator.")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_to_sympy(node.left, allowed_var, sym_var)
        right = _eval_ast_to_sympy(node.right, allowed_var, sym_var)

        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right.free_symbols:
                raise UnsupportedMathError("Division by a variable is outside linear equations.")
            if simplify(right) == 0:
                raise UnsupportedMathError("Division by zero is undefined.")
            return left / right
        if isinstance(node.op, ast.Pow):
            if right.free_symbols or not right.is_Integer:
                raise UnsupportedMathError("Only small integer exponents are supported.")
            exp_int = int(right)
            if exp_int < 0 or exp_int > MAX_EXPONENT:
                raise UnsupportedMathError("Exponent out of supported range.")
            return left**exp_int
        raise SafeParseError("Unsupported binary operator.")

    raise SafeParseError(f"Disallowed syntax: {type(node).__name__}")


def _parse_side(side_text: str, allowed_var: str, sym_var: Symbol):
    """Parse one side of an equation using the restricted AST whitelist."""
    if not side_text:
        raise SafeParseError("Empty side of equation.")
    try:
        tree = ast.parse(side_text, mode="eval")
    except SyntaxError as exc:
        raise SafeParseError("Invalid equation syntax.") from exc

    if _ast_depth(tree) > MAX_AST_DEPTH:
        raise SafeParseError("Expression nesting is too deep.")

    return _eval_ast_to_sympy(tree, allowed_var, sym_var)


def _format_solution_set(sol_set) -> str:
    """Format a SymPy real solution set into a concise human-readable string."""
    if sol_set == S.Reals:
        return "All real numbers"
    if sol_set == S.EmptySet:
        return "No solution (∅)"
    if isinstance(sol_set, FiniteSet):
        items = ", ".join(str(v) for v in sol_set)
        return "{" + items + "}"
    return str(sol_set)


def parse_linear_equation(raw_line: str, variable: str = "x") -> ParsedEquation:
    """Safely parse and solve a single linear equation over the real numbers."""
    if len(raw_line) > MAX_LINE_LENGTH:
        raise SafeParseError("Equation line is too long.")

    normalized = normalize_equation_text(raw_line)
    if not normalized:
        raise SafeParseError("Empty equation line.")

    if normalized.count("=") != 1:
        raise SafeParseError("Each line must contain exactly one '=' sign.")

    lhs_str, rhs_str = normalized.split("=", 1)
    sym_var = Symbol(variable, real=True)
    lhs = _parse_side(lhs_str, variable, sym_var)
    rhs = _parse_side(rhs_str, variable, sym_var)
    expr = lhs - rhs

    try:
        poly = Poly(expr, sym_var)
    except PolynomialError as exc:
        raise UnsupportedMathError("Only linear polynomial equations are supported.") from exc

    if poly.total_degree() > 1:
        raise UnsupportedMathError("Only linear equations (degree 1) are supported.")

    sol_set = solveset(expr, sym_var, domain=S.Reals)
    if not (sol_set == S.Reals or sol_set == S.EmptySet or isinstance(sol_set, FiniteSet)):
        raise ValueError("Uncertain solution set type.")

    return ParsedEquation(
        original_text=raw_line.strip(),
        normalized_text=normalized,
        lhs=lhs,
        rhs=rhs,
        solution_set=sol_set,
        solution_display=_format_solution_set(sol_set),
    )


def _detect_misconception(prev_norm: str, curr_norm: str) -> str:
    """Classify a specific misconception only when a deterministic pattern holds."""
    # Look for a numeric factor multiplying a parenthesized sum/diff in previous line
    # that disappears in the current line.
    if re.search(r"\d+\*\([^()]*[+-][^()]*\)", prev_norm) and "(" not in curr_norm:
        return "DISTRIBUTIVE_PROPERTY"
    return "SOLUTION_SET_CHANGED"


def diagnose_transcript(transcript: str, variable: str = "x") -> Diagnosis:
    """Analyze a multi-line equation transcript and locate the earliest invalid step."""
    lines = [line.strip() for line in transcript.splitlines() if line.strip()]
    if not lines:
        return Diagnosis(
            status="needs_more_steps",
            first_error_index=None,
            checks=[],
            message="Enter at least two lines: the original equation and your first step.",
        )

    parsed_equations: list[ParsedEquation] = []
    checks: list[StepCheck] = []

    for idx, line in enumerate(lines):
        try:
            parsed = parse_linear_equation(line, variable=variable)
            parsed_equations.append(parsed)
            checks.append(
                StepCheck(
                    line_index=idx,
                    original_text=line,
                    normalized_text=parsed.normalized_text,
                    parse_status="ok",
                    solution_display=parsed.solution_display,
                    transition_status="initial" if idx == 0 else "not_checked",
                )
            )
        except SafeParseError as exc:
            checks.append(
                StepCheck(
                    line_index=idx,
                    original_text=line,
                    parse_status="parse_error",
                    transition_status="not_checked",
                    message=str(exc),
                )
            )
            return Diagnosis(
                status="parse_error",
                first_error_index=None,
                checks=checks,
                explanation_key="PARSING_UNCERTAIN",
                message=f"Line {idx + 1} could not be read cleanly: {exc} Please edit the transcription.",
            )
        except UnsupportedMathError as exc:
            checks.append(
                StepCheck(
                    line_index=idx,
                    original_text=line,
                    parse_status="unsupported",
                    transition_status="not_checked",
                    message=str(exc),
                )
            )
            return Diagnosis(
                status="unsupported",
                first_error_index=None,
                checks=checks,
                explanation_key="UNSUPPORTED_MATH",
                message=f"Line {idx + 1} is outside the supported linear-equation scope: {exc}",
            )
        except Exception:
            checks.append(
                StepCheck(
                    line_index=idx,
                    original_text=line,
                    parse_status="uncertain",
                    transition_status="not_checked",
                    message="Could not reliably verify this line.",
                )
            )
            return Diagnosis(
                status="uncertain",
                first_error_index=None,
                checks=checks,
                explanation_key="PARSING_UNCERTAIN",
                message=f"Line {idx + 1} could not be verified reliably. Please check the formatting.",
            )

    if len(parsed_equations) < 2:
        return Diagnosis(
            status="needs_more_steps",
            first_error_index=None,
            checks=checks,
            message="Add at least one working step below the original equation so I can check the transition.",
        )

    # Compare adjacent solution sets; stop blaming after the earliest mismatch.
    for idx in range(1, len(parsed_equations)):
        prev_eq = parsed_equations[idx - 1]
        curr_eq = parsed_equations[idx]

        if prev_eq.solution_set == curr_eq.solution_set:
            checks[idx].transition_status = "valid"
            checks[idx].message = "Equivalent to previous step."
        else:
            checks[idx].transition_status = "first_error"
            checks[idx].message = "Earliest step that changes the solution set."
            for downstream_idx in range(idx + 1, len(checks)):
                checks[downstream_idx].transition_status = "downstream"
                checks[downstream_idx].message = "Downstream of the first error (not blamed separately)."

            explanation_key = _detect_misconception(
                prev_eq.normalized_text, curr_eq.normalized_text
            )
            if explanation_key == "DISTRIBUTIVE_PROPERTY":
                msg = (
                    f"Line {idx + 1} (`{curr_eq.original_text}`) changes the equation's solution. "
                    "This may be a distributive-property slip when expanding brackets."
                )
            else:
                msg = (
                    f"Line {idx + 1} (`{curr_eq.original_text}`) changes the equation's solution; "
                    "let's inspect the operation you applied."
                )

            return Diagnosis(
                status="error_found",
                first_error_index=idx,
                checks=checks,
                explanation_key=explanation_key,
                message=msg,
                last_valid_index=idx - 1,
            )

    return Diagnosis(
        status="all_steps_valid",
        first_error_index=None,
        checks=checks,
        message="Every step preserves the solution set. Nice work!",
        last_valid_index=len(parsed_equations) - 1,
    )


def verify_correction(
    previous_valid_line: str, corrected_line: str, variable: str = "x"
) -> CorrectionResult:
    """Verify a student's corrected equation against the last valid equation."""
    try:
        prev_eq = parse_linear_equation(previous_valid_line, variable=variable)
    except Exception as exc:
        return CorrectionResult(
            accepted=False,
            status="uncertain",
            message=f"Could not verify the reference equation: {exc}",
        )

    try:
        corr_eq = parse_linear_equation(corrected_line, variable=variable)
    except SafeParseError as exc:
        return CorrectionResult(
            accepted=False,
            status="parse_error",
            message=f"Please check the syntax of your correction: {exc}",
        )
    except UnsupportedMathError as exc:
        return CorrectionResult(
            accepted=False,
            status="unsupported",
            message=f"That correction is outside one-variable linear equations: {exc}",
        )
    except Exception:
        return CorrectionResult(
            accepted=False,
            status="uncertain",
            message="Could not reliably verify that correction. Please check the formatting.",
        )

    if prev_eq.solution_set == corr_eq.solution_set:
        return CorrectionResult(
            accepted=True,
            status="accepted",
            message=(
                f"Verified! `{corr_eq.original_text}` keeps the exact same solution as "
                f"`{prev_eq.original_text}`."
            ),
            normalized_text=corr_eq.normalized_text,
            solution_display=corr_eq.solution_display,
        )

    return CorrectionResult(
        accepted=False,
        status="incorrect",
        message=(
            f"`{corr_eq.original_text}` still changes the solution compared to "
            f"`{prev_eq.original_text}`. Check each term carefully and try again."
        ),
        normalized_text=corr_eq.normalized_text,
        solution_display=corr_eq.solution_display,
    )
