"""Domain validator router and correction verifier for STEPWISE."""

from __future__ import annotations

import re

from core.models import CorrectionResult, DomainDiagnosis
from core.validators.algebra_validator import (
    validate_linear_steps,
    validate_quadratic_or_polynomial,
)
from core.validators.ap_validator import validate_ap
from core.validators.coordinate_geometry_validator import validate_coordinate_geometry
from core.validators.mensuration_validator import validate_mensuration
from core.validators.probability_validator import validate_probability
from core.validators.statistics_validator import validate_statistics
from core.validators.trigonometry_validator import validate_trigonometry
from core.validators.word_problem_validator import (
    validate_word_problem_quadratic,
    validate_word_problem_simultaneous,
)

SUPPORTED_DOMAINS = {
    "linear_equations",
    "quadratic_equations",
    "polynomials",
    "arithmetic_progressions",
    "coordinate_geometry",
    "trigonometry",
    "mensuration",
    "statistics",
    "probability",
    "word_problem_quadratic",
    "word_problem_simultaneous",
}


def classify_domain_deterministic(question: str, steps: list[str]) -> str:
    """Deterministically classify a Class 10 problem into a supported domain."""
    text = (question + "\n" + "\n".join(steps)).lower()

    if "prove" in question.lower() or "irrational" in text:
        return "unsupported"
    if "probability" in text or "balls" in text or "favourable outcomes" in text:
        return "probability"
    if "frequenc" in text or "mean" in text or "σfx" in text or "σx" in text:
        return "statistics"
    if "cylinder" in text or "volume" in text or "surface area" in text or "cm³" in text:
        return "mensuration"
    if any(t in text for t in ("sin ", "cos ", "tan ", "sin(", "cos(", "tan(")):
        return "trigonometry"
    if "distance" in text or re_has_two_points(question):
        return "coordinate_geometry"
    if (
        re.search(r"\bap\b", text)
        or "arithmetic progression" in text
        or "common difference" in text
        or "first term" in text
        or re.search(r"\d+(?:st|nd|rd|th)\s+term", text)
        or "a_n" in text
        or "a_10" in text
        or "(n-1)d" in text.replace(" ", "")
        or "(n - 1)d" in text
    ):
        return "arithmetic_progressions"
    if "ticket" in text or ("a + c" in text and "2a + c" in text):
        return "word_problem_simultaneous"
    if "rectangle" in text and "area" in text:
        return "word_problem_quadratic"
    if "p(x)" in text or "zeroes" in text or "coefficients" in text:
        return "polynomials"
    if "x²" in text or "x^2" in text:
        return "quadratic_equations"
    if "=" in "\n".join(steps):
        return "linear_equations"
    return "unsupported"


def re_has_two_points(question: str) -> bool:
    import re

    return len(re.findall(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)", question)) >= 2


def validate_domain_attempt(
    question: str,
    steps: list[str],
    domain_hint: str | None = None,
    sample_id: str | None = None,
) -> DomainDiagnosis:
    """Route a problem and student steps to the appropriate deterministic validator."""
    det_domain = classify_domain_deterministic(question, steps)
    domain = det_domain if det_domain != "unsupported" else (domain_hint or "unsupported")

    if domain == "quadratic_equations" or domain == "polynomials":
        return validate_quadratic_or_polynomial(question, steps, domain=domain, sample_id=sample_id)
    if domain == "arithmetic_progressions":
        return validate_ap(question, steps, sample_id=sample_id)
    if domain == "coordinate_geometry":
        return validate_coordinate_geometry(question, steps, sample_id=sample_id)
    if domain == "trigonometry":
        return validate_trigonometry(question, steps, sample_id=sample_id)
    if domain == "mensuration":
        return validate_mensuration(question, steps, sample_id=sample_id)
    if domain == "statistics":
        return validate_statistics(question, steps, sample_id=sample_id)
    if domain == "probability":
        return validate_probability(question, steps, sample_id=sample_id)
    if domain == "word_problem_quadratic":
        return validate_word_problem_quadratic(question, steps, sample_id=sample_id)
    if domain == "word_problem_simultaneous":
        return validate_word_problem_simultaneous(question, steps, sample_id=sample_id)
    if domain == "linear_equations":
        return validate_linear_steps(question, steps, sample_id=sample_id)

    return DomainDiagnosis(
        sample_id=sample_id,
        domain="unsupported",
        first_error_step=None,
        error_type="unsupported_domain",
        concept=None,
        reasoning="This problem is outside the currently supported Class 10 validator domains.",
        status="unsupported",
        suggested_hint="This topic is outside our supported Class 10 checks; please review manually.",
        next_action="explain_uncertainty",
    )


def verify_domain_correction(
    question: str,
    domain: str,
    original_steps: list[str],
    error_step_1based: int,
    corrected_step_text: str,
) -> CorrectionResult:
    """Independently verify a student's corrected step by re-running the domain validator."""
    if not corrected_step_text.strip():
        return CorrectionResult(
            accepted=False,
            status="parse_error",
            message="Please enter a corrected step before checking.",
        )

    # Replace the erroneous step (and drop downstream invalid steps so we test the repair cleanly)
    idx = max(0, error_step_1based - 1)
    prefix = list(original_steps[:idx])
    candidate_steps = prefix + [corrected_step_text.strip()]

    recheck = validate_domain_attempt(question, candidate_steps, domain_hint=domain)
    if recheck.status == "no_error":
        return CorrectionResult(
            accepted=True,
            status="accepted",
            message=f"Verified! `{corrected_step_text.strip()}` is mathematically valid.",
        )
    if recheck.status == "uncertain":
        return CorrectionResult(
            accepted=False,
            status="uncertain",
            message=f"Could not verify `{corrected_step_text.strip()}`: {recheck.reasoning}",
        )
    return CorrectionResult(
        accepted=False,
        status="incorrect",
        message=f"`{corrected_step_text.strip()}` still has an issue: {recheck.reasoning}",
    )
