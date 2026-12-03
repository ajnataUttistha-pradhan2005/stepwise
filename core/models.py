"""Typed data models for STEPWISE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

OCRStatus = Literal["ok", "unavailable", "error", "empty"]
ParseStatus = Literal["ok", "parse_error", "unsupported", "uncertain"]
TransitionStatus = Literal[
    "initial",
    "valid",
    "first_error",
    "downstream",
    "not_checked",
]
DiagnosisStatus = Literal[
    "error_found",
    "all_steps_valid",
    "needs_more_steps",
    "parse_error",
    "unsupported",
    "uncertain",
]
DomainDiagnosisStatus = Literal[
    "verified",
    "likely",
    "uncertain",
    "unsupported",
    "no_error",
]
LearnerMode = Literal["quick", "support"]


@dataclass
class OCRResult:
    """Structured result from the OCR adapter."""

    text: str
    status: OCRStatus
    engine: str
    message: str | None = None
    raw_text: str = ""


@dataclass
class ExtractedStep:
    """Single extracted reasoning step from a notebook photograph."""

    step_number: int
    transcription: str
    uncertain: bool = False


@dataclass
class ExtractionResult:
    """Structured question and step extraction from Gemma Vision."""

    question: str
    steps: list[ExtractedStep] = field(default_factory=list)
    uncertain_regions: list[str] = field(default_factory=list)
    needs_manual_review: bool = True
    status: OCRStatus = "ok"
    engine: str = "gemma4:e2b"
    message: str | None = None
    raw_response: str = ""


@dataclass
class StepCheck:
    """Verification details for a single equation or reasoning step."""

    line_index: int
    original_text: str
    normalized_text: str | None = None
    parse_status: ParseStatus = "ok"
    solution_display: str | None = None
    transition_status: TransitionStatus = "not_checked"
    message: str | None = None


@dataclass
class Diagnosis:
    """Overall mathematical diagnosis across linear-equation steps."""

    status: DiagnosisStatus
    first_error_index: int | None
    checks: list[StepCheck] = field(default_factory=list)
    explanation_key: str | None = None
    message: str = ""
    last_valid_index: int | None = None


@dataclass
class DomainDiagnosis:
    """Unified multi-topic diagnosis returned by all domain validators."""

    sample_id: str | None
    domain: str
    first_error_step: int | None  # 1-based step number, or None if no error / unsupported
    error_type: str | None
    concept: str | None
    reasoning: str
    evidence: list[str] = field(default_factory=list)
    status: DomainDiagnosisStatus = "uncertain"
    suggested_hint: str = ""
    next_action: str = "ask_guiding_question"
    step_checks: list[StepCheck] = field(default_factory=list)
    correct_step_hint: str | None = None
    final_answer: str | None = None


@dataclass
class CorrectionResult:
    """Outcome of verifying a student's corrected step."""

    accepted: bool
    status: Literal["accepted", "incorrect", "parse_error", "unsupported", "uncertain"]
    message: str
    normalized_text: str | None = None
    solution_display: str | None = None


@dataclass
class TutorState:
    """Explicit pedagogical state for the adaptive tutor."""

    hint_level: int = 1
    confusion_count: int = 0
    requested_example: bool = False
    correction_attempts: int = 0
    hint_history: list[str] = field(default_factory=list)
    learner_mode: LearnerMode | None = None
    solved: bool = False
    last_action: str = "ask_guiding_question"
    chat_history: list[dict[str, str]] = field(default_factory=list)

