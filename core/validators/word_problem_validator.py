"""Word-problem validators (quadratic translation/expansion and simultaneous equations)."""

from __future__ import annotations

import re

from sympy import S, Symbol, expand, linsolve, simplify, solveset

from core.models import DomainDiagnosis, StepCheck
from core.validators.common import (
    ExpressionParseError,
    safe_parse_equation,
    strip_step_prefix,
)


def validate_word_problem_quadratic(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate rectangle/area quadratic word-problem translation and expansion (e.g. HW08)."""
    q_low = question.lower()
    diff_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:cm|m)?\s*(?:greater|more|longer)\s+than", q_low)
    area_m = re.search(r"area\s+is\s+(\d+(?:\.\d+)?)", q_low)

    if not (diff_m and area_m):
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="word_problem_quadratic",
            first_error_step=None,
            error_type=None,
            concept=None,
            reasoning="Could not extract dimension difference and area from word problem.",
            status="uncertain",
            suggested_hint="Check that the relationship between length, width, and area is clear.",
            next_action="request_transcription_review",
        )

    diff_val = float(diff_m.group(1))
    diff_int = int(diff_val) if diff_val.is_integer() else diff_val
    area_val = float(area_m.group(1))
    area_int = int(area_val) if area_val.is_integer() else area_val

    x = Symbol("x", real=True)
    expected_expr = expand(x * (x + diff_int) - area_int)
    expected_roots = solveset(expected_expr, x, domain=S.Reals)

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
        if low.startswith("let ") or low.startswith("length"):
            checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Valid variable/relationship setup."))
            continue

        if "=" in step:
            try:
                lhs, rhs, expr = safe_parse_equation(step, allowed_vars=("x",))
                if solveset(expr, x, domain=S.Reals) == expected_roots:
                    checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Equivalent quadratic equation."))
                else:
                    first_err = idx
                    reason = (
                        f"Expanding x(x + {diff_int}) multiplies both terms inside the brackets by x, "
                        f"giving x² + {diff_int}x = {area_int}. In `{step}`, the {diff_int}x term was omitted or altered."
                    )
                    evidence = [
                        f"Expected expanded form: x^2 + {diff_int}*x - {area_int} = 0",
                        f"Student step gives: {expand(lhs - rhs)} = 0",
                    ]
                    checks.append(StepCheck(idx - 1, step, transition_status="first_error", message=reason))
            except ExpressionParseError:
                checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))
        else:
            checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if first_err is None:
        return DomainDiagnosis(
            sample_id=sample_id,
            domain="word_problem_quadratic",
            first_error_step=None,
            error_type=None,
            concept="distributive_expansion_x_times_x_plus_2",
            reasoning="Word-problem setup and quadratic expansion are valid.",
            status="no_error",
            suggested_hint="Great job translating and solving the word problem!",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="word_problem_quadratic",
        first_error_step=first_err,
        error_type="incorrect_algebraic_expansion",
        concept="distributive_expansion_x_times_x_plus_2",
        reasoning=reason,
        evidence=evidence,
        status="verified",
        suggested_hint="Look at how you expanded x(x + 2): did x multiply both terms inside the brackets?",
        next_action="ask_guiding_question",
        step_checks=checks,
    )


def validate_word_problem_simultaneous(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Validate simultaneous-equations word problems (e.g. HW09)."""
    cleaned_steps = [strip_step_prefix(s).rstrip(".") for s in steps if strip_step_prefix(s)]
    # Collect equation lines and check consistency
    eq_lines: list[tuple[int, object]] = []
    var_names: set[str] = set()
    for step in cleaned_steps:
        if step.lower().startswith("let "):
            found = re.findall(r"\b([a-z])\s*=", step.lower())
            var_names.update(found)
    if not var_names:
        var_names = {"a", "c"} if any("a" in s and "c" in s for s in cleaned_steps) else {"x", "y"}
    var_list = sorted(var_names)
    syms = [Symbol(v, real=True) for v in var_list]

    checks: list[StepCheck] = []
    parsed_eqs = []

    for idx, step in enumerate(cleaned_steps, start=1):
        if step.lower().startswith("let "):
            checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Variable definition."))
            continue

        # Handle prose step like "Subtracting the first equation from the second gives a = 4"
        eq_candidate = step
        gives_m = re.search(r"gives\s+(.+)$", step, flags=re.IGNORECASE)
        if gives_m:
            eq_candidate = gives_m.group(1).strip()

        if "=" in eq_candidate:
            try:
                _, _, expr = safe_parse_equation(eq_candidate, allowed_vars=var_list)
                parsed_eqs.append((idx, step, expr))
                checks.append(StepCheck(idx - 1, step, transition_status="valid", message="Valid linear equation."))
                continue
            except ExpressionParseError:
                pass
        checks.append(StepCheck(idx - 1, step, parse_status="uncertain", transition_status="not_checked"))

    if len(parsed_eqs) >= 2 and len(syms) == 2:
        base_sol = linsolve([parsed_eqs[0][2], parsed_eqs[1][2]], syms)
        if not base_sol:
            return DomainDiagnosis(
                sample_id=sample_id,
                domain="word_problem_simultaneous",
                first_error_step=2,
                error_type="inconsistent_system",
                concept="simultaneous_equations_elimination",
                reasoning="The two equations do not have a unique solution.",
                status="verified",
                suggested_hint="Check the coefficients in both equations against the word problem.",
                next_action="ask_guiding_question",
                step_checks=checks,
            )
        sol_tuple = next(iter(base_sol))
        subs_map = dict(zip(syms, sol_tuple))
        for idx, step, expr in parsed_eqs[2:]:
            if simplify(expr.subs(subs_map)) != 0:
                checks[idx - 1].transition_status = "first_error"
                return DomainDiagnosis(
                    sample_id=sample_id,
                    domain="word_problem_simultaneous",
                    first_error_step=idx,
                    error_type="incorrect_elimination_or_substitution",
                    concept="simultaneous_equations_elimination",
                    reasoning=f"Step {idx} (`{step}`) does not hold for the system's solution {subs_map}.",
                    evidence=[f"Expected values from the first two equations: {subs_map}"],
                    status="verified",
                    suggested_hint="Recheck the subtraction or substitution step.",
                    next_action="ask_guiding_question",
                    step_checks=checks,
                )

        return DomainDiagnosis(
            sample_id=sample_id,
            domain="word_problem_simultaneous",
            first_error_step=None,
            error_type=None,
            concept="simultaneous_equations_elimination",
            reasoning="All equations and elimination/substitution steps are mathematically valid.",
            evidence=[f"System solution verified: {subs_map}"],
            status="no_error",
            suggested_hint="Excellent work! Both equations and your solution are completely accurate.",
            next_action="acknowledge_understanding",
            step_checks=checks,
        )

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="word_problem_simultaneous",
        first_error_step=None,
        error_type=None,
        concept=None,
        reasoning="Could not verify enough simultaneous equations.",
        status="uncertain",
        suggested_hint="Please list both equations clearly, one per line.",
        next_action="request_transcription_review",
        step_checks=checks,
    )
