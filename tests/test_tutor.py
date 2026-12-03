"""Unit tests for the STEPWISE adaptive tutor policy."""

from __future__ import annotations

from core.math_engine import diagnose_transcript
from core.models import TutorState
from core.tutor import (
    acknowledge_understanding,
    escalate_on_confusion,
    get_current_hint,
    show_simpler_example,
)


def test_first_hint_is_socratic_and_does_not_reveal_answer() -> None:
    diag = diagnose_transcript("3(x+2)=2x+11\n3x+2=2x+11\nx+2=11\nx=9")
    state = TutorState()
    hint1 = get_current_hint(diag, state)
    assert "?" in hint1
    assert "3x+6=2x+11" not in hint1
    assert "x=5" not in hint1
    assert state.hint_history == [hint1]


def test_confusion_escalates_and_never_repeats_hint() -> None:
    diag = diagnose_transcript("3(x+2)=2x+11\n3x+2=2x+11\nx+2=11\nx=9")
    state = TutorState()
    h1 = get_current_hint(diag, state)
    h2 = escalate_on_confusion(diag, state)
    h3 = escalate_on_confusion(diag, state)
    h4 = escalate_on_confusion(diag, state)
    h5 = escalate_on_confusion(diag, state)

    assert state.confusion_count == 4
    assert len({h1, h2, h3, h4, h5}) == 5


def test_show_simpler_example_jumps_to_example_and_marks_state() -> None:
    diag = diagnose_transcript("3(x+2)=2x+11\n3x+2=2x+11")
    state = TutorState()
    get_current_hint(diag, state)
    ex = show_simpler_example(diag, state)
    assert state.requested_example is True
    assert state.hint_level >= 3
    assert "2(y + 4)" in ex


def test_acknowledge_understanding_prompts_correction() -> None:
    state = TutorState()
    msg = acknowledge_understanding(state)
    assert "Check my correction" in msg


def test_explicit_full_solution_request_triggers_provide_full_solution() -> None:
    from core.tutor import get_initial_domain_hint, respond_to_student_turn
    from core.validators import validate_domain_attempt

    q = "An AP has first term a = 3 and common difference d = 4. Find the 10th term."
    steps = ["a_n = a + (n - 1)d", "a_10 = 3 + 10(4)", "a_10 = 43"]
    d = validate_domain_attempt(q, steps, sample_id="HW02")
    d.final_answer = "a_10 = 39"
    state = TutorState(learner_mode="quick")
    get_initial_domain_hint(d, state)

    turn = respond_to_student_turn(
        q, steps, d, state, "Please give me the full answer with steps", use_gemma=False
    )
    assert turn.action == "provide_full_solution"
    assert "39" in turn.reply
