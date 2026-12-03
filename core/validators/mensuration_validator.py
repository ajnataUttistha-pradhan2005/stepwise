"""Mensuration validator (formula selection, substitution, calculation, units)."""

from __future__ import annotations

import re

from sympy import Rational, pi, simplify

from core.models import DomainDiagnosis, StepCheck
from core.validators.common import ExpressionParseError, safe_parse_expr, strip_step_prefix


def validate_mensuration(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate cylinder volume/surface-area steps (e.g. HW05)."""
    q_low = question.lower()
    wants_volume = "volume" in q_low
    is_cylinder = "cylinder" in q_low

    r_m = re.search(r"radius\s*(?:=|is|of)?\s*(-?\d+(?:\.\d+)?)", q_low)
    h_m = re.search(r"height\s*(?:=|is|of)?\s*(-?\d+(?:\.\d+)?)", q_low)
    pi_val = Rational(22, 7) if "22/7" in q_low else pi

    if not (is_cylinder and wants_volume and r_m and h_m):
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="mensuration",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Question is outside supported cylinder volume checks.",
            status="unsupported",
            suggested_hint="Check the shape, target quantity (volume/area), and dimensions.",
            next_action="explain_uncertainty",
        )

    r_val = Rational(r_m.group(1))
    h_val = Rational(h_m.group(1))
    expected_vol = simplify(pi_val * (r_val**2) * h_val)
    csa_val = simplify(2 * pi_val * r_val * h_val)

    cleaned_steps = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    checks: list[StepCheck] = []
    first_err: int | None = None
    reason = ""
    evidence: list[str] = []

    for idx, step in enumerate(cleaned_steps, start=1):
        if first_err is not None:
            checks.append(StepCheck(idx - 1, step, transition_status="downstream", message="Downstream of first error."))
            continue

        rhs = step.split("=", 1)[1].strip() if "=" in step else step
        # Strip units like cm^3, cm³, cm^2, cm²
        rhs_no_units = re.sub(r"\s*(?:cm|m)\s*(?:\^[23]|[²³])?\s*$", "", rhs, flags=re.IGNORECASE).strip()

        # Symbolic formula check
        if "r" in rhs_no_units and "h" in rhs_no_units:
            try:
                expr = safe_parse_expr(rhs_no_units, allowed_vars=("r", "h"))
                vol_ref = safe_parse_expr("pi * r^2 * h", allowed_vars=("r", "h"))
                csa_ref = safe_parse_expr("2 * pi * r * h", allowed_vars=("r", "h"))
                if simplify(expr - vol_ref) == 0:
                    checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Correct cylinder volume formula."))
                    continue
                first_err = idx
                if simplify(expr - csa_ref) == 0:
                    reason = "Used the curved surface area formula (2*pi*r*h) instead of the cylinder volume formula (pi*r^2*h)."
                    evidence = [
                        "Question asks for the volume of a cylinder.",
                        "2*pi*r*h is curved surface area, not volume.",
                    ]
                else:
                    reason = "The formula written does not match cylinder volume (pi*r^2*h)."
                    evidence = [f"Student wrote: {step}"]
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
                continue
            except ExpressionParseError:
                pass

        # Numerical substitution / answer check
        try:
            rhs_sub = rhs_no_units.replace("pi", str(pi_val)) if "22/7" in q_low else rhs_no_units
            val = simplify(safe_parse_expr(rhs_sub, allowed_vars=()))
            if abs(float(val.evalf()) - float(expected_vol.evalf())) < 1e-3:
                # Check units on final line if units are present
                if "cm²" in step or "cm^2" in step:
                    first_err = idx
                    reason = "Volume requires cubic units (cm³), not square units (cm²)."
                    evidence = ["Volume is 3-dimensional, so units must be cm³."]
                    checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
                else:
                    checks.append(StepCheck(idx - 1, step, transition_status="valid", message=f"Matches {expected_vol}."))
            else:
                first_err = idx
                if abs(float(val.evalf()) - float(csa_val.evalf())) < 1e-3:
                    reason = "Computed curved surface area (2*pi*r*h) instead of volume (pi*r^2*h)."
                else:
                    reason = f"Evaluates to {val}, whereas volume is {expected_vol}."
                evidence = [f"Expected {expected_vol}, got {val}."]
                checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
        except ExpressionParseError:
            checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if first_err is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="mensuration",
            first_error_step=None,
            error_type=None,
            concept="cylinder_volume_formula",
            reasoning="Formula, substitution, calculation, and units are valid.",
            status="no_error",
            suggested_hint="Great work! Your volume formula and calculation are correct.",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="mensuration",
        first_error_step=first_err,
        error_type="wrong_formula_selection",
        concept="cylinder_volume_vs_csa_formula",
        reasoning=reason,
        evidence=evidence,
        status="verified",
        suggested_hint="Check the formula you chose: is 2πrh for volume, or is it for curved surface area?",
        next_action="ask_guiding_question",
        step_checks=checks,
    )
