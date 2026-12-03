"""Gemma 4 Vision image understanding for handwritten maths notebooks."""

from __future__ import annotations

import base64
import io
import re

from PIL import Image

from core.gemma_client import GemmaClient, extract_json_object
from core.models import ExtractedStep, ExtractionResult
from core.ocr import validate_and_preprocess_image
from core.validators.common import strip_step_prefix

VISION_MAX_EDGE = 1280

EXTRACTION_PROMPT = """You are reading a student's handwritten Class 10 mathematics notebook photograph.
Extract the mathematics question and each numbered working step.

Rules:
- Preserve mathematical symbols, superscripts (^2), subscripts (a_10, x1), fractions (a/b), square roots (sqrt(...)), equations, signs, and units.
- Separate the question from the student's working steps.
- Do NOT solve the problem or fix the student's mistakes. Transcribe exactly what the student wrote.
- Do NOT include "1." or "2." inside the "transcription" string; put only the math expression/text.
- If any part is unclear or ambiguous, mark "uncertain": true on that step and list it in "uncertain_regions".

Return ONLY valid JSON matching this schema:
{
  "question": "string",
  "steps": [
    {"step_number": 1, "transcription": "string", "uncertain": false}
  ],
  "uncertain_regions": [],
  "needs_manual_review": false
}"""


def _parse_plain_text_fallback(raw: str) -> tuple[str, list[ExtractedStep]]:
    """Fallback parser if Vision returns readable text without valid JSON."""
    question = ""
    steps: list[ExtractedStep] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        q_m = re.match(r"^(?:question|q)\s*[:.-]\s*(.+)$", line, flags=re.IGNORECASE)
        if q_m and not question:
            question = q_m.group(1).strip()
            continue
        step_m = re.match(r"^(?:step\s*)?(\d+)\s*[.):-]\s*(.+)$", line, flags=re.IGNORECASE)
        if step_m:
            steps.append(
                ExtractedStep(
                    step_number=int(step_m.group(1)),
                    transcription=step_m.group(2).strip(),
                    uncertain=False,
                )
            )
    return question, steps


def extract_question_and_steps(
    image_bytes: bytes,
    client: GemmaClient | None = None,
) -> ExtractionResult:
    """Preprocess an uploaded image and extract question + steps via Gemma Vision."""
    processed_img, err = validate_and_preprocess_image(image_bytes)
    if err or processed_img is None:
        return ExtractionResult(
            question="",
            steps=[],
            needs_manual_review=True,
            status="error",
            engine="gemma_vision",
            message=err or "Invalid image.",
        )

    # Cap longest edge at 1280px for fast, reliable local Gemma Vision inference.
    w, h = processed_img.size
    if max(w, h) > VISION_MAX_EDGE:
        scale = VISION_MAX_EDGE / float(max(w, h))
        processed_img = processed_img.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))),
            Image.Resampling.LANCZOS,
        )

    buf = io.BytesIO()
    processed_img.save(buf, format="PNG")
    b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

    gemma = client or GemmaClient(timeout=120)
    resp = gemma.chat(
        messages=[{"role": "user", "content": EXTRACTION_PROMPT}],
        images_b64=[b64_img],
        expect_json=True,
        timeout=120,
        retry_once=False,
    )

    # If strict JSON mode returned invalid_json, retry once without format="json"
    if not resp.ok and resp.error_type == "invalid_json":
        resp = gemma.chat(
            messages=[{"role": "user", "content": EXTRACTION_PROMPT}],
            images_b64=[b64_img],
            expect_json=False,
            timeout=120,
            retry_once=False,
        )
        if resp.ok:
            resp.parsed_json = extract_json_object(resp.content)

    if not resp.ok:
        status = "unavailable" if resp.error_type in ("connection_error", "model_not_found") else "error"
        return ExtractionResult(
            question="",
            steps=[],
            needs_manual_review=True,
            status=status,
            engine=gemma.model,
            message=resp.error_message or "Could not read image with local Gemma Vision.",
            raw_response=resp.content,
        )

    data = resp.parsed_json or extract_json_object(resp.content) or {}
    question = str(data.get("question", "")).strip()
    raw_steps = data.get("steps") or []
    steps: list[ExtractedStep] = []

    if isinstance(raw_steps, list):
        for idx, item in enumerate(raw_steps, start=1):
            if isinstance(item, dict):
                raw_text = (
                    item.get("transcription")
                    or item.get("text")
                    or item.get("equation")
                    or item.get("step")
                    or item.get("content")
                    or ""
                )
                text = strip_step_prefix(str(raw_text).strip())
                if text:
                    steps.append(
                        ExtractedStep(
                            step_number=int(item.get("step_number", idx)),
                            transcription=text,
                            uncertain=bool(item.get("uncertain", False)),
                        )
                    )
            elif isinstance(item, str) and item.strip():
                steps.append(
                    ExtractedStep(
                        step_number=idx,
                        transcription=strip_step_prefix(item.strip()),
                        uncertain=False,
                    )
                )

    # Plain-text fallback if JSON had no steps
    if not question and not steps and resp.content:
        question, steps = _parse_plain_text_fallback(resp.content)

    uncertain_regions = [
        str(r) for r in (data.get("uncertain_regions") or []) if str(r).strip()
    ]
    needs_review = bool(
        data.get("needs_manual_review", False)
        or uncertain_regions
        or any(s.uncertain for s in steps)
    )

    if not question and not steps:
        return ExtractionResult(
            question="",
            steps=[],
            uncertain_regions=uncertain_regions,
            needs_manual_review=True,
            status="empty",
            engine=gemma.model,
            message="No readable question or steps were extracted. Please enter them manually.",
            raw_response=resp.content,
        )

    return ExtractionResult(
        question=question,
        steps=steps,
        uncertain_regions=uncertain_regions,
        needs_manual_review=needs_review,
        status="ok",
        engine=gemma.model,
        message=None,
        raw_response=resp.content,
    )
