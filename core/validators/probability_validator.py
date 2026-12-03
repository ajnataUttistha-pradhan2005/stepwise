"""Probability validator (favourable outcomes vs total outcomes)."""

from __future__ import annotations

import re

from sympy import Rational, simplify

from core.models import DomainDiagnosis, StepCheck
from core.validators.common import ExpressionParseError, safe_parse_expr, strip_step_prefix


def validate_probability(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate single-event probability steps (e.g. HW07)."""
    q_low = question.lower()
    # Extract "<count> <colour/label> balls" or items
    counts = re.findall(r"(\d+)\s+([a-z]+)\s+(?:balls?|marbles?|cards?|items?)", q_low)
    target_m = re.search(r"probability\s+of\s+(?:selecting|drawing|getting|picking)\s+(?:a\s+)?([a-z]+)", q_low)

    if len(counts) < 2 or not target_m:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="probability",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Could not extract item counts and target event from the probability question.",
            status="uncertain",
            suggested_hint="Check that item counts and the target event are clearly stated.",
            next_action="request_transcription_review",
        )

    count_map = {label: int(cnt) for cnt, label in counts}
    target_label = target_m.group(1)
    if target_label not in count_map:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="probability",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning=f"Could not find count for '{target_label}'.",
            status="uncertain",
            suggested_hint="Verify the target outcome in the question.",
            next_action="request_transcription_review",
        )

    total = sum(count_map.values())
    fav = count_map[target_label]
    expected_prob = Rational(fav, total)

    cleaned_steps = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    checks: list[StepCheck] = []
    first_err: int | None = None
    reason = ""
    evidence: list[str] = []

    for idx, step in enumerate(cleaned_steps, start=1):
        if first_err is not None:
            checks.append(StepCheck(idx - 1, step, transition_status="downstream", message="Downstream of first error."))
            continue

        low = step.lower()
        if "favourable" in low and "total" in low:
            checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Correct probability definition."))
            continue

        if "=" in step:
            rhs = step.split("=", 1)[1].strip()
            try:
                val = simplify(safe_parse_expr(rhs, allowed_vars=()))
                if simplify(val - expected_prob) == 0:
                    checks.append(StepCheck(idx - 1, step, transition_status="valid", message=f"Matches {expected_prob}."))
                else:
                    first_err = idx
                    other_matches = [lbl for lbl, c in count_map.items() if lbl != target_label and simplify(val - Rational(c, total)) == 0]
                    if other_matches:
                        reason = f"Counted {other_matches[0]} outcomes ({count_map[other_matches[0]]}) instead of {target_label} outcomes ({fav})."
                        evidence = [
                            f"Question asks for P({target_label}), and there are {fav} {target_label} items out of {total}.",
                            f"Student wrote {rhs}, which corresponds to {other_matches[0]}.",
                        ]
                    else:
                        reason = f"Probability evaluates to {val}, whereas P({target_label}) = {expected_prob}."
                        evidence = [f"Expected {expected_prob}, got {val}."]
                    checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
            except ExpressionParseError:
                checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))
        else:
            checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if first_err is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="probability",
            first_error_step=None,
            error_type=None,
            concept="favourable_outcomes_count",
            reasoning="Probability formula and calculation are valid.",
            status="no_error",
            suggested_hint="Nice work! Your favourable and total outcome counts are accurate.",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="probability",
        first_error_step=first_err,
        error_type="wrong_favourable_outcomes",
        concept="favourable_outcomes_count",
        reasoning=reason,
        evidence=evidence,
        status="verified",
        suggested_hint=f"Check the numerator: how many {target_label} balls are in the bag?",
        next_action="ask_guiding_question",
        step_checks=checks,
    )
