"""Gemma 4 text reasoning and deterministic cross-check layer for STEPWISE."""

from __future__ import annotations

from typing import Any

from core.gemma_client import GemmaClient
from core.models import DomainDiagnosis, TutorState
from core.validators import SUPPORTED_DOMAINS, validate_domain_attempt

CLASSIFY_AND_DIAGNOSE_PROMPT = """You are a Class 10 mathematics diagnostic assistant.
Given a student's question and numbered steps, classify the domain and identify the earliest incorrect step (if any).

Allowed domains:
linear_equations, quadratic_equations, polynomials, arithmetic_progressions,
coordinate_geometry, trigonometry, mensuration, statistics, probability,
word_problem_quadratic, word_problem_simultaneous, unsupported

Return ONLY valid JSON:
{
  "domain": "one of the allowed domains",
  "first_error_step": null or integer (1-based),
  "misconception": "short phrase or null",
  "reasoning": "one concise sentence"
}"""


def propose_with_gemma(
    question: str,
    steps: list[str],
    client: GemmaClient | None = None,
) -> dict[str, Any] | None:
    """Ask local Gemma 4 to classify the domain and propose a preliminary diagnosis."""
    gemma = client or GemmaClient(timeout=45)
    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, start=1))
    user_msg = f"Question: {question}\nStudent steps:\n{numbered}"
    resp = gemma.chat(
        messages=[
            {"role": "system", "content": CLASSIFY_AND_DIAGNOSE_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        expect_json=True,
        timeout=45,
        retry_once=False,
    )
    if not resp.ok or not resp.parsed_json:
        return None
    return resp.parsed_json


def diagnose_problem(
    question: str,
    steps: list[str],
    sample_id: str | None = None,
    use_gemma: bool = True,
    client: GemmaClient | None = None,
) -> DomainDiagnosis:
    """Run Gemma text reasoning (optional) and independently verify via domain validators."""
    gemma_proposal = propose_with_gemma(question, steps, client=client) if use_gemma else None
    domain_hint = None
    if gemma_proposal:
        proposed_domain = str(gemma_proposal.get("domain", "")).strip()
        if proposed_domain in SUPPORTED_DOMAINS:
            domain_hint = proposed_domain

    # Deterministic validator is the mathematical authority.
    diag = validate_domain_attempt(
        question=question,
        steps=steps,
        domain_hint=domain_hint,
        sample_id=sample_id,
    )

    # Cross-check: if Gemma proposed a different first_error_step, record note in evidence
    # without overriding a verified deterministic diagnosis.
    if gemma_proposal and diag.status in ("verified", "no_error"):
        g_err = gemma_proposal.get("first_error_step")
        if g_err != diag.first_error_step:
            diag.evidence.append(
                f"Independent validator confirmed step {diag.first_error_step} "
                f"(overriding preliminary LLM proposal: {g_err})."
            )
    return diag


def generate_gemma_tutor_reply(
    diagnosis: DomainDiagnosis,
    tutor_state: TutorState,
    action: str,
    student_message: str,
    fallback_text: str,
    client: GemmaClient | None = None,
    question: str = "",
    allow_full_solution: bool = False,
) -> str:
    """Use Gemma to phrase a natural-language tutoring response constrained by policy."""
    gemma = client or GemmaClient(timeout=45)
    profile = tutor_state.learner_mode or "quick"

    if allow_full_solution:
        system_prompt = (
            "You are STEPWISE, a clear and encouraging Class 10 maths tutor. "
            "The student explicitly asked for the complete worked solution. "
            "Provide the full step-by-step solution clearly using LaTeX ($...$ for inline and $$...$$ for display equations), "
            "briefly noting where the original attempt slipped and ending with the final answer."
        )
    else:
        system_prompt = (
            "You are STEPWISE, a patient Class 10 maths tutor. "
            "Read the conversation history carefully! "
            "If the student just answered your guiding question correctly (for example 'n - 1 = 10 - 1 = 9'), "
            "warmly confirm they are RIGHT — NEVER tell them they made a mistake — and invite them to apply it to fix the step. "
            "Format all mathematical expressions using clean inline LaTeX ($...$, e.g. $x^2 - 5x + 6 = 0$, $\\sqrt{9 + 16}$, $\\pi r^2 h$). "
            "NEVER reveal the final numerical answer or the full corrected solution unless action is provide_full_solution. "
            "Be natural and concise (1-3 sentences), never robotic."
        )

    history_lines = []
    for item in tutor_state.chat_history[-6:]:
        role = item.get("role", "student").capitalize()
        history_lines.append(f"{role}: {item.get('content', '')}")
    history_block = "\n".join(history_lines) if history_lines else "(start of conversation)"

    context = (
        f"Question: {question}\n"
        f"Learner profile: {profile}\n"
        f"Domain: {diagnosis.domain}\n"
        f"First error step: {diagnosis.first_error_step}\n"
        f"Validator diagnosis: {diagnosis.reasoning}\n"
        f"Required tutor action: {action}\n"
        f"Policy guidance: {fallback_text}\n"
        f"Recent conversation:\n{history_block}\n"
        f"Latest student message: {student_message}"
    )
    resp = gemma.chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context},
        ],
        expect_json=False,
        timeout=45,
        retry_once=False,
    )
    if not resp.ok or not resp.content:
        return fallback_text

    reply = resp.content.strip()
    # Guard against premature full-answer reveal when not explicitly requested
    if (
        not allow_full_solution
        and diagnosis.final_answer
        and not tutor_state.solved
        and diagnosis.final_answer in reply
    ):
        return fallback_text
    return reply
