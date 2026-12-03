"""Unit tests for the STEPWISE safe math parser and diagnosis engine."""

from __future__ import annotations

from core.math_engine import (
    diagnose_transcript,
    normalize_equation_text,
    parse_linear_equation,
    verify_correction,
)


def test_demo_oracle_catches_first_error_and_marks_downstream() -> None:
    transcript = "\n".join(
        [
            "3(x+2)=2x+11",
            "3x+2=2x+11",
            "x+2=11",
            "x=9",
        ]
    )
    diag = diagnose_transcript(transcript)
    assert diag.status == "error_found"
    assert diag.first_error_index == 1
    assert diag.last_valid_index == 0
    assert diag.explanation_key == "DISTRIBUTIVE_PROPERTY"
    assert diag.checks[0].transition_status == "initial"
    assert diag.checks[1].transition_status == "first_error"
    assert diag.checks[2].transition_status == "downstream"
    assert diag.checks[3].transition_status == "downstream"


def test_correct_distribution_is_accepted() -> None:
    transcript = "\n".join(
        [
            "3(x+2)=2x+11",
            "3x+6=2x+11",
            "x+6=11",
            "x=5",
        ]
    )
    diag = diagnose_transcript(transcript)
    assert diag.status == "all_steps_valid"
    assert diag.first_error_index is None
    assert all(c.transition_status in ("initial", "valid") for c in diag.checks)

    corr = verify_correction("3(x+2)=2x+11", "3x+6=2x+11")
    assert corr.accepted is True
    assert corr.status == "accepted"


def test_sign_error_changes_solution_set() -> None:
    diag = diagnose_transcript("2x-3=7\n2x=7-3\n2x=4\nx=2")
    assert diag.status == "error_found"
    assert diag.first_error_index == 1
    assert diag.explanation_key == "SOLUTION_SET_CHANGED"


def test_subtracting_same_term_from_both_sides_accepted() -> None:
    diag = diagnose_transcript("5x+4=2x+13\n3x+4=13\n3x=9\nx=3")
    assert diag.status == "all_steps_valid"


def test_multiplying_both_sides_by_nonzero_constant_accepted() -> None:
    diag = diagnose_transcript("0.5x+1=3\nx+2=6\nx=4")
    assert diag.status == "all_steps_valid"


def test_equivalent_rearranged_forms_and_identities_accepted() -> None:
    diag = diagnose_transcript("2x+4=2(x+2)\n2x+4=2x+4")
    assert diag.status == "all_steps_valid"
    assert diag.checks[0].solution_display == "All real numbers"


def test_one_line_transcript_requests_more_steps() -> None:
    diag = diagnose_transcript("3(x+2)=2x+11")
    assert diag.status == "needs_more_steps"
    assert diag.first_error_index is None


def test_empty_and_malformed_lines_handled() -> None:
    empty_diag = diagnose_transcript("   \n\n ")
    assert empty_diag.status == "needs_more_steps"

    no_eq = diagnose_transcript("3x+2=5\n3x+2")
    assert no_eq.status == "parse_error"

    double_eq = diagnose_transcript("3x=5\nx=5=3")
    assert double_eq.status == "parse_error"


def test_nonlinear_and_extra_variable_are_unsupported_not_wrong() -> None:
    quad = diagnose_transcript("x^2=4\nx=2")
    assert quad.status == "unsupported"
    assert quad.first_error_index is None

    rational = diagnose_transcript("1/x=2\n1=2x")
    assert rational.status == "unsupported"

    other_var = diagnose_transcript("y+2=5\ny=3")
    assert other_var.status == "unsupported"


def test_malicious_input_rejected_safely() -> None:
    payload = "__import__('os').system('echo pwned') = 1"
    diag = diagnose_transcript(f"x+1=2\n{payload}")
    assert diag.status == "parse_error"
    assert diag.first_error_index is None


def test_latex_normalization_handles_common_wrappers() -> None:
    norm = normalize_equation_text(r"$3\left(x + 2\right) = 2\cdot x + 11$")
    assert norm == "3*(x+2)=2*x+11"
    parsed = parse_linear_equation(r"$\frac{x}{2} + 1 = 3$")
    assert parsed.solution_display == "{4}"
