"""Arithmetic Progression (AP) validator."""

from __future__ import annotations

import re

from sympy import Rational, simplify

from core.models import DomainDiagnosis, StepCheck
from core.validators.common import ExpressionParseError, safe_parse_expr, strip_step_prefix


def validate_ap(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate AP nth-term formula and substitution steps (e.g. HW02)."""
    a_m = re.search(r"\ba\s*=\s*(-?\d+(?:\.\d+)?)", question)
    d_m = re.search(r"\bd\s*=\s*(-?\d+(?:\.\d+)?)", question)
    n_m = re.search(r"(\d+)(?:st|nd|rd|th)\s+term", question, flags=re.IGNORECASE)

    if not (a_m and d_m and n_m):
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="arithmetic_progressions",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Could not extract a, d, and n from the AP question.",
            status="uncertain",
            suggested_hint="Check that first term a, common difference d, and term index n are clearly stated.",
            next_action="request_transcription_review",
        )

    a_val = Rational(a_m.group(1))
    d_val = Rational(d_m.group(1))
    n_val = int(n_m.group(1))
    expected_nth = a_val + (n_val - 1) * d_val

    cleaned_steps = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    checks: list[StepCheck] = []
    first_err: int | None = None
    reason = ""
    evidence: list[str] = []

    for idx, step in enumerate(cleaned_steps, start=1):
        if first_err is not None:
            checks.append(StepCheck(idx - 1, step, transition_status="downstream", message="Downstream of first error."))
            continue

        # Formula line: a_n = a + (n - 1)d (also tolerate OCR 'an' or 'am')
        if re.search(r"^(?:a_?n|am)\s*=", step, flags=re.IGNORECASE) and "n" in step:
            rhs = step.split("=", 1)[1]
            try:
                expr = safe_parse_expr(rhs, allowed_vars=("a", "n", "d"))
                ref = safe_parse_expr("a + (n - 1)*d", allowed_vars=("a", "n", "d"))
                if simplify(expr - ref) == 0:
                    checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Correct nth-term formula."))
                    continue
                first_err = idx
                reason = "The nth-term formula for an AP is a_n = a + (n - 1)d."
                evidence = [f"Student wrote: {step}"]
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
                continue
            except ExpressionParseError:
                pass

        if "=" in step:
            rhs = step.split("=", 1)[1]
            try:
                val = simplify(safe_parse_expr(rhs, allowed_vars=()))
                if simplify(val - expected_nth) == 0:
                    checks.append(StepCheck(idx - 1, step, transition_status="valid", message=f"Evaluates to {expected_nth}."))
                else:
                    first_err = idx
                    used_n_instead = simplify(val - (a_val + n_val * d_val)) == 0
                    if used_n_instead:
                        reason = f"Used n ({n_val}) instead of (n - 1) ({n_val - 1}) when multiplying by d = {d_val}."
                        evidence = [
                            f"Expected a + (n - 1)d = {a_val} + ({n_val} - 1)({d_val}) = {expected_nth}.",
                            f"Student step evaluates to {val}, which equals a + n*d.",
                        ]
                    else:
                        reason = f"Step evaluates to {val}, whereas the {n_val}th term is {expected_nth}."
                        evidence = [f"Expected value: {expected_nth}, got {val}."]
                    checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
            except ExpressionParseError:
                checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))
        else:
            checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if first_err is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="arithmetic_progressions",
            first_error_step=None,
            error_type=None,
            concept="ap_nth_term_substitution",
            reasoning="All AP steps are valid.",
            status="no_error",
            suggested_hint="Nice work! Your AP formula and substitution are correct.",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="arithmetic_progressions",
        first_error_step=first_err,
        error_type="formula_substitution_error",
        concept="ap_nth_term_substitution",
        reasoning=reason,
        evidence=evidence,
        status="verified",
        suggested_hint=f"Look at the formula you wrote: when n = {n_val}, what should (n - 1) be?",
        next_action="ask_guiding_question",
        step_checks=checks,
    )
