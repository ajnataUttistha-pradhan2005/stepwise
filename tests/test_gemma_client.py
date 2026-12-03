"""Unit tests for GemmaClient, image_understanding, and reasoning cross-checks."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import requests
from PIL import Image

from core.gemma_client import GemmaClient, extract_json_object
from core.image_understanding import extract_question_and_steps
from core.reasoning import diagnose_problem


def _png_bytes() -> bytes:
    img = Image.new("RGB", (200, 100), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_extract_json_object_handles_fences_and_garbage() -> None:
    assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_object('Here is the JSON:\n{"domain": "trigonometry"}\nDone.') == {
        "domain": "trigonometry"
    }
    assert extract_json_object("not json at all") is None


def test_gemma_client_handles_connection_error_and_timeout() -> None:
    client = GemmaClient()
    with patch("core.gemma_client.requests.post", side_effect=requests.exceptions.ConnectionError("refused")):
        res = client.chat([{"role": "user", "content": "hi"}])
    assert res.ok is False
    assert res.error_type == "connection_error"

    with patch("core.gemma_client.requests.post", side_effect=requests.exceptions.Timeout("timeout")):
        res_t = client.chat([{"role": "user", "content": "hi"}], retry_once=False)
    assert res_t.ok is False
    assert res_t.error_type == "timeout"


def test_gemma_client_handles_404_and_invalid_json() -> None:
    client = GemmaClient()
    mock_404 = MagicMock(status_code=404)
    with patch("core.gemma_client.requests.post", return_value=mock_404):
        res = client.chat([{"role": "user", "content": "hi"}])
    assert res.ok is False
    assert res.error_type == "model_not_found"

    mock_bad_json = MagicMock(status_code=200)
    mock_bad_json.json.return_value = {"message": {"content": "sorry I cannot"}}
    with patch("core.gemma_client.requests.post", return_value=mock_bad_json):
        res2 = client.chat([{"role": "user", "content": "hi"}], expect_json=True)
    assert res2.ok is False
    assert res2.error_type == "invalid_json"


def test_image_understanding_structured_extraction_and_fallback() -> None:
    fake_client = MagicMock(spec=GemmaClient)
    fake_client.model = "gemma4:e2b"
    fake_client.chat.return_value = MagicMock(
        ok=True,
        content='{"question": "Solve x^2-5x+6=0", "steps": [{"step_number": 1, "transcription": "x^2-5x+6=0", "uncertain": false}], "uncertain_regions": [], "needs_manual_review": false}',
        parsed_json={
            "question": "Solve x^2-5x+6=0",
            "steps": [{"step_number": 1, "transcription": "x^2-5x+6=0", "uncertain": False}],
            "uncertain_regions": [],
            "needs_manual_review": False,
        },
    )
    ext = extract_question_and_steps(_png_bytes(), client=fake_client)
    assert ext.status == "ok"
    assert ext.question == "Solve x^2-5x+6=0"
    assert len(ext.steps) == 1

    # Fallback when Ollama unavailable
    fake_client.chat.return_value = MagicMock(
        ok=False, error_type="connection_error", error_message="offline", content=""
    )
    ext2 = extract_question_and_steps(_png_bytes(), client=fake_client)
    assert ext2.status == "unavailable"
    assert ext2.needs_manual_review is True


def test_reasoning_overrides_wrong_llm_step_with_validator() -> None:
    fake_client = MagicMock(spec=GemmaClient)
    fake_client.chat.return_value = MagicMock(
        ok=True,
        parsed_json={"domain": "quadratic_equations", "first_error_step": 1, "reasoning": "wrong guess"},
    )
    diag = diagnose_problem(
        "Solve x² - 5x + 6 = 0.",
        ["x² - 5x + 6 = 0", "(x - 1)(x - 6) = 0", "x = 1, 6"],
        sample_id="HW01",
        use_gemma=True,
        client=fake_client,
    )
    assert diag.first_error_step == 2
    assert diag.status == "verified"
    assert any("overriding preliminary LLM proposal" in e for e in diag.evidence)
