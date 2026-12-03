"""Algebra validators: quadratic equations, polynomials, simultaneous, and linear equations."""

from __future__ import annotations

import re

from sympy import FiniteSet, Poly, S, Symbol, expand, simplify, solveset

from core.math_engine import diagnose_transcript
from core.models import DomainDiagnosis, StepCheck
from core.validators.common import (
    ExpressionParseError,
    safe_parse_equation,
    safe_parse_expr,
    strip_step_prefix,
)


def _extract_root_set(step_text: str, var: str = "x") -> set | None:
    """Parse 'x = 1, 6' or 'x = 2 and 3' into a set of SymPy numbers."""
    cleaned = strip_step_prefix(step_text).rstrip(".")
    m = re.match(rf"^{var}\s*=\s*(.+)$", cleaned, flags=re.IGNORECASE)
    if not m:
        return None
    rhs = m.group(1)
    parts = re.split(r",|\band\b|\bor\b", rhs)
    roots = set()
    for p in parts:
        p = p.strip()
        if not p:
            continue
        try:
            roots.add(simplify(safe_parse_expr(p, allowed_vars=())))
        except ExpressionParseError:
            return None
    return roots or None


def validate_quadratic_or_polynomial(
    question: str,
    steps: list[str],
    domain: str,
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate quadratic factorisation/solving (HW01) and polynomial zeroes (HW10)."""
    x = Symbol("x", real=True)
    cleaned_steps = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    if not cleaned_steps:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain=domain,
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="No working steps provided.",
            status="uncertain",
            suggested_hint="Enter at least one step of your working.",
            next_action="request_transcription_review",
        )

    # Determine target polynomial / equation from question or step 1.
    target_poly_expr = None
    q_eq_match = re.search(r"([xX][^=,\n.?]+=[^,\n.?]+)", question.replace("²", "^2"))
    if q_eq_match:
        try:
            _, _, target_poly_expr = safe_parse_equation(q_eq_match.group(1), allowed_vars=("x",))
        except ExpressionParseError:
            target_poly_expr = None

    if target_poly_expr is None:
        p_match = re.search(r"p\s*\(\s*x\s*\)\s*=\s*([^,\n.?]+)", question.replace("²", "^2"))
        if p_match:
            try:
                target_poly_expr = safe_parse_expr(p_match.group(1), allowed_vars=("x",))
            except ExpressionParseError:
                target_poly_expr = None

    if target_poly_expr is None and "=" in cleaned_steps[0]:
        try:
            _, _, target_poly_expr = safe_parse_equation(cleaned_steps[0], allowed_vars=("x",))
        except ExpressionParseError:
            pass

    if target_poly_expr is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain=domain,
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Could not extract a polynomial or quadratic equation from the question.",
            status="uncertain",
            suggested_hint="Check that the equation is written clearly in terms of x.",
            next_action="request_transcription_review",
        )

    expected_roots = solveset(target_poly_expr, x, domain=S.Reals)
    checks: list[StepCheck] = []
    first_err: int | None = None
    err_reason = ""
    err_concept = ""
    err_evidence: list[str] = []
    hint = ""

    for idx, step in enumerate(cleaned_steps, start=1):
        if first_err is not None:
            checks.append(StepCheck(idx - 1, step, transition_status="downstream", message="Downstream of first error."))
            continue

        # Check Vieta sum / product lines (polynomials HW10)
        sum_match = re.match(r"^sum(?:\s+of\s+zeroes)?\s*=\s*(.+)$", step, flags=re.IGNORECASE)
        prod_match = re.match(r"^product(?:\s+of\s+zeroes)?\s*=\s*(.+)$", step, flags=re.IGNORECASE)
        if sum_match or prod_match:
            poly = Poly(target_poly_expr, x)
            coeffs = poly.all_coeffs()  # [a, b, c] for degree 2
            val_expr = (sum_match or prod_match).group(1).split("=")[-1].strip()
            try:
                val = simplify(safe_parse_expr(val_expr, allowed_vars=()))
            except ExpressionParseError:
                val = None
            if len(coeffs) == 3 and val is not None:
                a, b, c = coeffs
                expected_val = simplify(-b / a) if sum_match else simplify(c / a)
                if simplify(val - expected_val) == 0:
                    checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Matches coefficient relation."))
                    continue
                first_err = idx
                err_concept = "vieta_sum_product_relation"
                err_reason = f"Expected {expected_val}, but got {val}."
                err_evidence = [f"For ax^2+bx+c, sum = -b/a and product = c/a."]
                hint = "Check the signs in -b/a and c/a."
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=err_reason))
                continue

        # Check root listing e.g. x = 1, 6
        root_set = _extract_root_set(step)
        if root_set is not None:
            if isinstance(expected_roots, FiniteSet) and root_set == set(expected_roots):
                checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Correct roots."))
            else:
                first_err = idx
                err_concept = "incorrect_roots"
                err_reason = f"The roots {sorted(str(r) for r in root_set)} do not satisfy the equation."
                err_evidence = ["Substituting these values does not make the equation 0."]
                hint = "Substitute each root back into the original equation to check."
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=err_reason))
            continue

        # Check equation line
        if "=" in step:
            try:
                lhs, rhs, expr = safe_parse_equation(step, allowed_vars=("x",))
                step_roots = solveset(expr, x, domain=S.Reals)
                if step_roots == expected_roots:
                    checks.append(
                        StepCheck(
                            idx - 1,
                            step,
                            transition_status="initial" if idx == 1 else "valid",
                            message="Equivalent equation.",
                        )
                    )
                else:
                    first_err = idx
                    expanded_lhs = expand(lhs - rhs)
                    err_concept = (
                        "quadratic_factorisation_middle_term_sum"
                        if "(" in step
                        else "incorrect_algebraic_step"
                    )
                    err_reason = (
                        f"Expanding `{step}` gives `{expanded_lhs} = 0`, which does not match "
                        f"`{expand(target_poly_expr)} = 0`."
                    )
                    err_evidence = [
                        f"Target equation: {expand(target_poly_expr)} = 0",
                        f"Student step expands to: {expanded_lhs} = 0",
                    ]
                    hint = (
                        "Expand your brackets to check the middle x term. "
                        "What two numbers multiply to the constant term and add to the x coefficient?"
                    )
                    checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=err_reason))
            except ExpressionParseError:
                checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))
        else:
            checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if first_err is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain=domain,
            first_error_step=None,
            error_type=None,
            concept="polynomial_zeroes_and_vieta_relations" if domain == "polynomials" else "quadratic_solving",
            reasoning="All steps are mathematically valid.",
            evidence=["Every checked equation and relation matches the target expression."],
            status="no_error",
            suggested_hint="Great work! Everything checks out. Can you verify by substituting one root back?",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain=domain,
        first_error_step=first_err,
        error_type="incorrect_factorisation" if "factorisation" in err_concept else "incorrect_algebraic_transformation",
        concept=err_concept,
        reasoning=err_reason,
        evidence=err_evidence,
        status="verified",
        suggested_hint=hint,
        next_action="ask_guiding_question",
        step_checks=checks,
    )


def validate_linear_steps(question: str, steps: list[str], sample_id: str | None = None) -> DomainDiagnosis:
    """Wrap the existing linear-equation verifier into the shared DomainDiagnosis schema."""
    cleaned = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    diag = diagnose_transcript("\n".join(cleaned))
    if diag.status == "all_steps_valid":
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="linear_equations",
            first_error_step=None,
            error_type=None,
            concept="linear_equation_equivalence",
            reasoning=diag.message,
            status="no_error",
            suggested_hint="All steps preserve the solution set!",
            next_action="acknowledge_understanding",
            step_checks=diag.checks,
        )
    if diag.status == "error_found" and diag.first_error_index is not None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="linear_equations",
            first_error_step=diag.first_error_index + 1,
            error_type=diag.explanation_key or "SOLUTION_SET_CHANGED",
            concept=diag.explanation_key,
            reasoning=diag.message,
            evidence=[diag.message],
            status="verified",
            suggested_hint="Look at the highlighted step: does the operation preserve equality on both sides?",
            next_action="ask_guiding_question",
            step_checks=diag.checks,
        )
    return DomainDiagnosis(
        sample_id=sample_id,
        domain="linear_equations",
        first_error_step=None,
        error_type=diag.status,
        concept=None,
        reasoning=diag.message,
        status="uncertain" if diag.status in ("parse_error", "uncertain", "needs_more_steps") else "unsupported",
        suggested_hint=diag.message,
        next_action="request_transcription_review",
        step_checks=diag.checks,
    )
