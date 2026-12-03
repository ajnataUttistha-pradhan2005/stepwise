"""Deterministic unit tests for all 10 Class 10 domain validators (HW01-HW10 + edge cases)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.validators import validate_domain_attempt, verify_domain_correction

GT_PATH = Path(__file__).resolve().parent.parent / "assets" / "test_data" / "ground_truth.json"


def _load_gt() -> list[dict]:
    with GT_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)["samples"]


@pytest.mark.parametrize("sample", _load_gt(), ids=lambda s: s["sample_id"])
def test_ground_truth_sample_deterministic(sample: dict) -> None:
    diag = validate_domain_attempt(
        question=sample["question"],
        steps=sample["student_steps"],
        sample_id=sample["sample_id"],
    )
    assert diag.domain == sample["domain"]
    assert diag.first_error_step == sample["expected_first_error_step"]
    if sample["expected_first_error_step"] is None:
        assert diag.status == "no_error"
    else:
        assert diag.status == "verified"


def test_correction_verification_across_domains() -> None:
    # HW01 quadratic correction
    res1 = verify_domain_correction(
        "Solve x² - 5x + 6 = 0.",
        "quadratic_equations",
        ["x² - 5x + 6 = 0", "(x - 1)(x - 6) = 0", "x = 1, 6"],
        2,
        "(x - 2)(x - 3) = 0",
    )
    assert res1.accepted is True

    # HW03 coordinate geometry correction
    res3 = verify_domain_correction(
        "Find the distance between A(2, 3) and B(5, 7).",
        "coordinate_geometry",
        [
            "d = sqrt((x2 - x1)^2 + (y2 - y1)^2)",
            "d = sqrt((5 - 2)^2 + (7 - 3)^2)",
            "d = sqrt(3 + 16)",
            "d = sqrt(19)",
        ],
        3,
        "d = sqrt(9 + 16)",
    )
    assert res3.accepted is True

    # HW07 probability correction
    res7 = verify_domain_correction(
        "A bag contains 3 red balls and 2 blue balls. Find the probability of selecting a blue ball.",
        "probability",
        ["P(E) = favourable outcomes / total outcomes", "P(blue) = 3/5", "P(blue) = 0.6"],
        2,
        "P(blue) = 2/5",
    )
    assert res7.accepted is True


def test_unsupported_topic_fails_safely() -> None:
    diag = validate_domain_attempt(
        "Prove that root 2 is irrational.",
        ["Assume root 2 = p/q", "2q^2 = p^2"],
    )
    assert diag.domain == "unsupported"
    assert diag.status == "unsupported"
    assert diag.first_error_step is None


def test_to_student_latex_formats_readable_math() -> None:
    from core.validators.common import to_student_latex

    assert r"\sqrt{9 + 16}" in to_student_latex("d = sqrt(9 + 16)")
    assert "x^{2}" in to_student_latex("x**2 - 5*x + 6 = 0")
    assert r"\pi" in to_student_latex("V = pi*r^2*h")
