"""Statistics validator (weighted/grouped mean vs unweighted mean)."""

from __future__ import annotations

import re

from sympy import Rational, simplify

from core.models import DomainDiagnosis, StepCheck
from core.validators.common import ExpressionParseError, safe_parse_expr, strip_step_prefix


def validate_statistics(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate frequency-weighted mean calculations (e.g. HW06)."""
    q_low = question.lower()
    nums_blocks = re.findall(r"(\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)+)", q_low)
    if "mean" not in q_low or "frequenc" not in q_low or len(nums_blocks) < 2:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="statistics",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Could not extract values and frequencies for mean calculation.",
            status="uncertain",
            suggested_hint="Check that both data values and their frequencies are clearly listed.",
            next_action="request_transcription_review",
        )

    vals = [Rational(x.strip()) for x in nums_blocks[0].split(",")]
    freqs = [Rational(f.strip()) for f in nums_blocks[1].split(",")]
    if len(vals) != len(freqs) or sum(freqs) == 0:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="statistics",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Values and frequencies counts do not match.",
            status="uncertain",
            suggested_hint="Check that each value has a matching frequency.",
            next_action="request_transcription_review",
        )

    weighted_mean = simplify(sum(v * f for v, f in zip(vals, freqs)) / sum(freqs))
    unweighted_mean = simplify(sum(vals) / len(vals))

    cleaned_steps = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    checks: list[StepCheck] = []
    first_err: int | None = None
    reason = ""
    evidence: list[str] = []

    for idx, step in enumerate(cleaned_steps, start=1):
        if first_err is not None:
            checks.append(StepCheck(idx - 1, step, transition_status="downstream", message="Downstream of first error."))
            continue

        low = step.lower().replace(" ", "")
        # Formula line check
        if any(sym in low for sym in ("σx/n", "sumx/n", "∑x/n")) or ("sigma" in low and "f" not in low):
            first_err = idx
            reason = "Used unweighted mean formula (Σx / n) instead of frequency-weighted mean (Σfx / Σf)."
            evidence = [
                "The question provides frequencies for each value.",
                "Weighted mean requires multiplying each value by its frequency and dividing by Σf.",
            ]
            checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
            continue

        if "fx" in low and ("σf" in low or "∑f" in low or "/sumf" in low or "/f" in low):
            checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Correct frequency-weighted mean formula."))
            continue

        rhs = step.split("=", 1)[1].strip() if "=" in step else step
        rhs = rhs.replace("≈", "").strip()
        try:
            val = simplify(safe_parse_expr(rhs, allowed_vars=()))
            if abs(float(val.evalf()) - float(weighted_mean.evalf())) < 0.02:
                checks.append(StepCheck(idx - 1, step, transition_status="valid", message=f"Matches weighted mean {float(weighted_mean.evalf()):.2f}."))
            else:
                first_err = idx
                if abs(float(val.evalf()) - float(unweighted_mean.evalf())) < 0.02:
                    reason = "Ignored the frequencies and computed the simple average instead of Σfx / Σf."
                else:
                    reason = f"Evaluates to {val}, whereas the weighted mean is {weighted_mean}."
                evidence = [f"Expected {weighted_mean} (≈ {float(weighted_mean.evalf()):.2f}), got {val}."]
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
        except ExpressionParseError:
            checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if first_err is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="statistics",
            first_error_step=None,
            error_type=None,
            concept="weighted_mean_with_frequencies",
            reasoning="Frequency-weighted mean steps are valid.",
            status="no_error",
            suggested_hint="Well done! Your weighted mean calculation is accurate.",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="statistics",
        first_error_step=first_err,
        error_type="ignored_frequency_distribution",
        concept="weighted_mean_with_frequencies",
        reasoning=reason,
        evidence=evidence,
        status="verified",
        suggested_hint="Each value appears with a different frequency. Does Σx/n account for how many times each value occurs?",
        next_action="ask_guiding_question",
        step_checks=checks,
    )
