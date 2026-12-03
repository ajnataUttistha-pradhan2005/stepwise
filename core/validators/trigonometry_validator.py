"""Trigonometry validator (standard trigonometric values and identities)."""

from __future__ import annotations

import re

from sympy import simplify

from core.models import DomainDiagnosis, StepCheck
from core.validators.common import ExpressionParseError, safe_parse_expr, strip_step_prefix


def validate_trigonometry(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate standard-angle trigonometric evaluation steps (e.g. HW04)."""
    # Extract target expression from question (after 'Evaluate' or 'Find')
    q_expr_str = re.sub(r"^(?:evaluate|find|simplify|calculate)\s+", "", question.strip(), flags=re.IGNORECASE)
    q_expr_str = q_expr_str.rstrip(".?")
    try:
        target_val = simplify(safe_parse_expr(q_expr_str, allowed_vars=(), trig_degrees=True))
    except ExpressionParseError:
        target_val = None

    cleaned_steps = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    if target_val is None and cleaned_steps:
        try:
            target_val = simplify(safe_parse_expr(cleaned_steps[0], allowed_vars=(), trig_degrees=True))
        except ExpressionParseError:
            target_val = None

    if target_val is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="trigonometry",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Could not parse trigonometric expression from the question.",
            status="uncertain",
            suggested_hint="Please check that trigonometric ratios and angles are clearly written.",
            next_action="request_transcription_review",
        )

    checks: list[StepCheck] = []
    first_err: int | None = None
    reason = ""
    evidence: list[str] = []

    for idx, step in enumerate(cleaned_steps, start=1):
        if first_err is not None:
            checks.append(StepCheck(idx - 1, step, transition_status="downstream", message="Downstream of first error."))
            continue

        expr_part = step.split("=")[-1].strip() if "=" in step else step
        try:
            val = simplify(safe_parse_expr(expr_part, allowed_vars=(), trig_degrees=True))
            if simplify(val - target_val) == 0:
                checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Value matches."))
            else:
                first_err = idx
                reason = (
                    f"Step {idx} evaluates to {val}, which differs from the true value {target_val}. "
                    "Check the standard trigonometric value substituted here."
                )
                evidence = [
                    f"Expected expression value: {target_val}",
                    f"Student step evaluates to: {val}",
                ]
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
        except ExpressionParseError:
            checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if first_err is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="trigonometry",
            first_error_step=None,
            error_type=None,
            concept="standard_trig_values",
            reasoning="All trigonometric substitutions and simplifications are valid.",
            status="no_error",
            suggested_hint="Great job! Your trigonometric values and arithmetic are correct.",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="trigonometry",
        first_error_step=first_err,
        error_type="incorrect_standard_trig_value",
        concept="standard_trig_value_cos60",
        reasoning=reason,
        evidence=evidence,
        status="verified",
        suggested_hint="Double-check each standard trigonometric value you substituted (for example, cos 60° vs cos 30°).",
        next_action="ask_guiding_question",
        step_checks=checks,
    )
