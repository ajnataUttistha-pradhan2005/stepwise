"""Deterministic adaptive pedagogical policy + Gemma natural-language phrasing for STEPWISE."""

from __future__ import annotations

from dataclasses import dataclass

from core.gemma_client import GemmaClient
from core.models import CorrectionResult, Diagnosis, DomainDiagnosis, TutorState
from core.reasoning import generate_gemma_tutor_reply
from core.validators import verify_domain_correction

_DISTRIBUTIVE_HINTS: dict[int, str] = {
    1: (
        "Look at the number outside the brackets in the previous line. "
        "Does it multiply **every** term inside the brackets?"
    ),
    2: (
        "Remember the distributive property: `a(b + c) = ab + ac`. "
        "What do you get when you multiply the outside number by the **second** term inside the brackets?"
    ),
    3: (
        "Here is a simpler example: `2(y + 4)` becomes `2y + 8` because `2 × y = 2y` and `2 × 4 = 8`. "
        "Now apply that same rule to the brackets in your equation and write the corrected line."
    ),
    4: (
        "Let's take it one small piece at a time: keep the variable term you already expanded, "
        "and recalculate only the constant term by multiplying the outside number by the constant inside the brackets. "
        "What does that side become?"
    ),
}

_GENERIC_HINTS: dict[int, str] = {
    1: (
        "Compare your step with the last valid line side by side. "
        "What operation did you apply, and did it affect both sides of `=` equally?"
    ),
    2: (
        "Remember the balance rule for equations: whatever you add, subtract, multiply, or divide on one side of `=` "
        "must be applied to the **entire** other side as well."
    ),
    3: (
        "Here is a simpler example: starting from `x + 3 = 10`, subtracting `3` from both sides gives `x = 7` "
        "(whereas adding `3` to the right would give `x = 13`, which changes the solution). "
        "Check the sign and operation in your step."
    ),
    4: (
        "Let's break it into one small step: pick just one term you want to move or simplify, "
        "write down the opposite operation, and apply that exact operation to both sides. "
        "What is your updated equation?"
    ),
}

_EXTRA_LEVEL4_CHECKIN = (
    "Let's double-check together: start from the last valid line, change **only one** thing "
    "(either expand one bracket or move one term), and type that single line below so I can verify it."
)

_ANALOGOUS_EXAMPLES: dict[str, str] = {
    "quadratic_equations": "For example, $(x - 1)(x - 2)$ expands to $x^2 - 3x + 2$ (sum $1+2=3$, product $1\\times 2=2$).",
    "arithmetic_progressions": "For example, the 5th term starts at $a$ and adds $4$ differences: $a + (5 - 1)d$.",
    "coordinate_geometry": "For example, if the difference is $4$, inside the square root we write $4^2 = 16$, not $4$.",
    "trigonometry": "For example, $\\cos(60^\\circ) = \\sin(30^\\circ) = \\frac{1}{2}$, whereas $\\cos(30^\\circ) = \\frac{\\sqrt{3}}{2}$.",
    "mensuration": "For example, area of a circle is $\\pi r^2$, so cylinder volume is $(\\pi r^2)h$.",
    "statistics": "For example, values $2, 4$ with frequencies $1, 3$ have mean $\\frac{2\\times 1 + 4\\times 3}{1 + 3} = 3.5$.",
    "probability": "For example, with 1 green and 4 yellow balls, $P(\\text{green}) = \\frac{1}{5}$.",
    "word_problem_quadratic": "For example, $x(x + 3)$ multiplies both $x$ and $3$ to give $x^2 + 3x$.",
}


@dataclass
class TutorTurnResult:
    """Outcome of a single student-tutor interaction turn."""

    action: str
    reply: str
    correction_result: CorrectionResult | None = None


def _hint_bank_for(diagnosis: Diagnosis) -> dict[int, str]:
    if diagnosis.explanation_key == "DISTRIBUTIVE_PROPERTY":
        return _DISTRIBUTIVE_HINTS
    return _GENERIC_HINTS


def _record_hint(state: TutorState, hint: str) -> str:
    if not state.hint_history or state.hint_history[-1] != hint:
        state.hint_history.append(hint)
    return hint


def get_current_hint(diagnosis: Diagnosis, state: TutorState) -> str:
    """Return the current hint for the active hint level without repeating."""
    bank = _hint_bank_for(diagnosis)
    level = max(1, min(4, state.hint_level))
    hint = bank[level]
    if state.hint_history and state.hint_history[-1] == hint and level == 4:
        hint = _EXTRA_LEVEL4_CHECKIN
    return _record_hint(state, hint)


def escalate_on_confusion(diagnosis: Diagnosis, state: TutorState) -> str:
    """Advance the pedagogical strategy when the learner says they are confused."""
    state.confusion_count += 1
    if state.hint_level < 4:
        state.hint_level += 1
    return get_current_hint(diagnosis, state)


def show_simpler_example(diagnosis: Diagnosis, state: TutorState) -> str:
    """Jump to an analogous simpler example (hint level 3) or next scaffold."""
    state.requested_example = True
    if state.hint_level < 3:
        state.hint_level = 3
    elif state.hint_level == 3:
        state.hint_level = 4
    return get_current_hint(diagnosis, state)


def acknowledge_understanding(state: TutorState) -> str:
    """Prompt the learner to enter their corrected equation after they understand."""
    return (
        "Great! Type your corrected version of the highlighted step below and click "
        "**Check my correction**."
    )


def get_initial_domain_hint(diagnosis: DomainDiagnosis, state: TutorState) -> str:
    """Produce the initial Socratic hint for a multi-topic DomainDiagnosis."""
    if diagnosis.status == "no_error":
        hint = diagnosis.suggested_hint or "Your steps look mathematically sound! Can you do a quick check of your final result?"
        state.last_action = "acknowledge_understanding"
    elif diagnosis.status in ("uncertain", "unsupported"):
        hint = diagnosis.suggested_hint or "Please review the transcription or check that the problem is within Class 10 scope."
        state.last_action = diagnosis.next_action
    else:
        if state.learner_mode == "support":
            ex = _ANALOGOUS_EXAMPLES.get(diagnosis.domain, "")
            hint = f"{diagnosis.suggested_hint} {ex}".strip()
        else:
            hint = diagnosis.suggested_hint or "Inspect the highlighted step carefully—what rule or calculation changed?"
        state.last_action = "ask_guiding_question"
    state.chat_history.append({"role": "tutor", "content": hint})
    return _record_hint(state, hint)


def _wants_full_solution(low: str) -> bool:
    triggers = (
        "full answer",
        "full solution",
        "complete solution",
        "complete answer",
        "show solution",
        "show the solution",
        "give me the answer",
        "tell me the answer",
        "solve it",
        "all steps",
        "step by step solution",
    )
    return any(t in low for t in triggers)


def respond_to_student_turn(
    question: str,
    steps: list[str],
    diagnosis: DomainDiagnosis,
    state: TutorState,
    student_message: str,
    is_correction: bool = False,
    use_gemma: bool = True,
    client: GemmaClient | None = None,
) -> TutorTurnResult:
    """Process one student follow-up turn using the deterministic policy + optional Gemma phrasing."""
    msg = student_message.strip()
    low = msg.lower()
    state.chat_history.append({"role": "student", "content": msg})

    # 0. Explicit request for the full worked solution (allowed after initial Socratic hint)
    if _wants_full_solution(low):
        action = "provide_full_solution"
        fallback = (
            f"Here is the guidance for fixing **Step {diagnosis.first_error_step}**: "
            f"{diagnosis.reasoning}"
            + (f" Final answer: {diagnosis.final_answer}" if diagnosis.final_answer else "")
        )
        reply = (
            generate_gemma_tutor_reply(
                diagnosis,
                state,
                action,
                msg,
                fallback,
                client=client,
                question=question,
                allow_full_solution=True,
            )
            if use_gemma
            else fallback
        )
        state.last_action = action
        state.chat_history.append({"role": "tutor", "content": reply})
        return TutorTurnResult(action=action, reply=reply)

    # 1. No-error problem path (HW09, HW10)
    if diagnosis.status == "no_error":
        if "?" in msg or any(k in low for k in ("why", "check", "really worked")):
            action = "confirm_small_concept"
            fallback = f"Yes! {diagnosis.reasoning} Everything in your steps is consistent."
        else:
            action = "acknowledge_understanding"
            state.solved = True
            fallback = "Well done! Your reasoning and final check are both completely accurate."
        reply = (
            generate_gemma_tutor_reply(
                diagnosis, state, action, msg, fallback, client=client, question=question
            )
            if use_gemma
            else fallback
        )
        state.last_action = action
        state.chat_history.append({"role": "tutor", "content": reply})
        return TutorTurnResult(action=action, reply=reply)

    # 2. Uncertain / unsupported path
    if diagnosis.status in ("uncertain", "unsupported"):
        action = "request_transcription_review" if diagnosis.status == "uncertain" else "explain_uncertainty"
        fallback = diagnosis.suggested_hint or diagnosis.reasoning
        state.last_action = action
        state.chat_history.append({"role": "tutor", "content": fallback})
        return TutorTurnResult(action=action, reply=fallback)

    # 3. Verified error path: check correction if submitted
    if is_correction and diagnosis.first_error_step is not None:
        state.correction_attempts += 1
        corr = verify_domain_correction(
            question=question,
            domain=diagnosis.domain,
            original_steps=steps,
            error_step_1based=diagnosis.first_error_step,
            corrected_step_text=msg,
        )
        if corr.accepted:
            state.solved = True
            action = "verify_and_acknowledge"
            fallback = f"{corr.message} Great job spotting and fixing step {diagnosis.first_error_step}!"
        else:
            state.confusion_count += 1
            action = "simplify_concept"
            ex = _ANALOGOUS_EXAMPLES.get(diagnosis.domain, "")
            fallback = f"{corr.message} {ex}".strip()
        reply = (
            generate_gemma_tutor_reply(
                diagnosis, state, action, msg, fallback, client=client, question=question
            )
            if use_gemma
            else fallback
        )
        state.last_action = action
        state.chat_history.append({"role": "tutor", "content": reply})
        return TutorTurnResult(action=action, reply=reply, correction_result=corr)

    # 4. Confusion / needs-more-support turn
    if any(k in low for k in ("don't understand", "confused", "not sure", "mix up", "why can't", "why isn't")):
        state.confusion_count += 1
        state.hint_level = min(4, state.hint_level + 1)
        action = "simplify_concept"
        ex = _ANALOGOUS_EXAMPLES.get(diagnosis.domain, "")
        fallback = f"{diagnosis.suggested_hint} {ex}".strip()
    elif "?" in msg:
        action = "confirm_small_concept"
        fallback = "Yes, you're on the right track! Now apply that to write the corrected step."
    else:
        action = "request_correction"
        fallback = (
            f"Spot on! You got `{msg}` right. Now substitute that into **Step {diagnosis.first_error_step}** "
            "in the fix box below to verify your correction."
        )

    reply = (
        generate_gemma_tutor_reply(
            diagnosis, state, action, msg, fallback, client=client, question=question
        )
        if use_gemma
        else fallback
    )
    state.last_action = action
    state.chat_history.append({"role": "tutor", "content": reply})
    return TutorTurnResult(action=action, reply=reply)
