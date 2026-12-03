"""Coordinate geometry validator (distance formula)."""

from __future__ import annotations

import re

from sympy import Rational, simplify, sqrt

from core.models import DomainDiagnosis, StepCheck
from core.validators.common import ExpressionParseError, safe_parse_expr, strip_step_prefix


def validate_coordinate_geometry(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate 2D distance formula and intermediate arithmetic steps (e.g. HW03)."""
    pts = re.findall(
        r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)",
        question,
    )
    if len(pts) < 2:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="coordinate_geometry",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Could not extract two coordinate points from the question.",
            status="uncertain",
            suggested_hint="Ensure both points (x1, y1) and (x2, y2) are clearly written.",
            next_action="request_transcription_review",
        )

    x1, y1 = Rational(pts[0][0]), Rational(pts[0][1])
    x2, y2 = Rational(pts[1][0]), Rational(pts[1][1])
    dx = x2 - x1
    dy = y2 - y1
    expected_dist = simplify(sqrt(dx**2 + dy**2))

    cleaned_steps = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    checks: list[StepCheck] = []
    first_err: int | None = None
    reason = ""
    evidence: list[str] = []
    concept = "squaring_coordinate_difference"
    hint = ""

    for idx, step in enumerate(cleaned_steps, start=1):
        if first_err is not None:
            checks.append(StepCheck(idx - 1, step, transition_status="downstream", message="Downstream of first error."))
            continue

        rhs = step.split("=", 1)[1].strip() if "=" in step else step
        # Symbolic formula check
        if any(v in rhs for v in ("x1", "x2", "y1", "y2")):
            try:
                expr = safe_parse_expr(rhs, allowed_vars=("x1", "x2", "y1", "y2"))
                ref = safe_parse_expr("sqrt((x2-x1)^2 + (y2-y1)^2)", allowed_vars=("x1", "x2", "y1", "y2"))
                if simplify(expr - ref) == 0:
                    checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Correct distance formula."))
                    continue
                first_err = idx
                concept = "distance_formula"
                reason = "Distance formula is sqrt((x2 - x1)^2 + (y2 - y1)^2)."
                evidence = [f"Student wrote: {step}"]
                hint = "Check the signs and squares in the distance formula."
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
                continue
            except ExpressionParseError:
                pass

        try:
            val = simplify(safe_parse_expr(rhs, allowed_vars=()))
            if simplify(val - expected_dist) == 0:
                checks.append(StepCheck(idx - 1, step, transition_status="valid", message=f"Equivalent to {expected_dist}."))
            else:
                first_err = idx
                forgot_x_sq = simplify(val - sqrt(abs(dx) + dy**2)) == 0
                forgot_y_sq = simplify(val - sqrt(dx**2 + abs(dy))) == 0
                if forgot_x_sq:
                    reason = f"The difference ({x2} - {x1}) equals {dx}, which was not squared to {dx**2}."
                    evidence = [
                        "The preceding formula requires the squared coordinate difference.",
                        f"Student expression evaluates to {val} instead of {expected_dist}.",
                    ]
                    hint = f"Look closely at the first term inside the square root: what is ({dx}) squared?"
                elif forgot_y_sq:
                    reason = f"The difference ({y2} - {y1}) equals {dy}, which was not squared to {dy**2}."
                    evidence = [f"Expected {dy**2} for the second squared difference."]
                    hint = f"What is ({dy}) squared?"
                else:
                    reason = f"Step evaluates to {val}, which differs from the expected distance {expected_dist}."
                    evidence = [f"Expected {expected_dist}, got {val}."]
                    hint = "Check each squared difference inside the square root."
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
        except ExpressionParseError:
            checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if first_err is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="coordinate_geometry",
            first_error_step=None,
            error_type=None,
            concept="distance_formula",
            reasoning="All distance calculation steps are valid.",
            status="no_error",
            suggested_hint="Well done! Your distance formula and arithmetic are correct.",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="coordinate_geometry",
        first_error_step=first_err,
        error_type="incorrect_arithmetic_transformation",
        concept=concept,
        reasoning=reason,
        evidence=evidence,
        status="verified",
        suggested_hint=hint,
        next_action="ask_guiding_question",
        step_checks=checks,
    )
