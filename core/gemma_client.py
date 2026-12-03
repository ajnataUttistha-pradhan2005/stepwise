"""Reusable local Ollama client for Gemma 4 text and vision requests."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e2b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


@dataclass
class GemmaResponse:
    """Structured outcome from an Ollama chat request."""

    ok: bool
    content: str = ""
    parsed_json: dict[str, Any] | None = None
    error_type: str | None = None
    error_message: str | None = None
    model: str = OLLAMA_MODEL


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Safely extract and parse a JSON object from model output."""
    if not text or not isinstance(text, str):
        return None

    cleaned = text.strip()
    # Strip markdown code fences if present.
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        loaded = json.loads(cleaned)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...} block.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            loaded = json.loads(candidate)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            return None
    return None


class GemmaClient:
    """Local HTTP client for Ollama's /api/chat and /api/tags endpoints."""

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        timeout: int = 60,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def check_status(self, timeout: int = 3) -> tuple[bool, str]:
        """Check whether Ollama is reachable and the configured model is installed."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            if self.model in models or any(m.startswith(self.model) for m in models):
                return True, f"Ollama ready ({self.model})"
            return False, f"Model '{self.model}' not found in local Ollama."
        except requests.exceptions.ConnectionError:
            return False, "Local Ollama server is not running."
        except requests.exceptions.Timeout:
            return False, "Timed out checking local Ollama server."
        except Exception as exc:
            return False, f"Ollama status check failed ({type(exc).__name__})."

    def chat(
        self,
        messages: list[dict[str, Any]],
        images_b64: list[str] | None = None,
        expect_json: bool = False,
        timeout: int | None = None,
        retry_once: bool = True,
    ) -> GemmaResponse:
        """Send a text or image+text chat request to local Ollama."""
        req_timeout = timeout or self.timeout
        payload_messages = [dict(m) for m in messages]
        if images_b64 and payload_messages:
            payload_messages[-1]["images"] = images_b64

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": payload_messages,
            "stream": False,
            "think": False,
        }
        if expect_json:
            payload["format"] = "json"

        attempts = 2 if retry_once else 1
        last_err: GemmaResponse | None = None

        for attempt in range(attempts):
            try:
                resp = requests.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=req_timeout,
                )
                if resp.status_code == 404:
                    return GemmaResponse(
                        ok=False,
                        error_type="model_not_found",
                        error_message=f"Model '{self.model}' is not available in Ollama.",
                        model=self.model,
                    )
                if resp.status_code >= 500 and attempt + 1 < attempts:
                    last_err = GemmaResponse(
                        ok=False,
                        error_type="server_error",
                        error_message=f"Ollama returned HTTP {resp.status_code}.",
                        model=self.model,
                    )
                    continue
                resp.raise_for_status()
                body = resp.json()
                content = (body.get("message") or {}).get("content", "")
                if not isinstance(content, str):
                    return GemmaResponse(
                        ok=False,
                        error_type="malformed_response",
                        error_message="Ollama returned an unexpected response structure.",
                        model=self.model,
                    )

                parsed = extract_json_object(content) if expect_json else None
                if expect_json and parsed is None:
                    return GemmaResponse(
                        ok=False,
                        content=content,
                        error_type="invalid_json",
                        error_message="Model response could not be parsed as valid JSON.",
                        model=self.model,
                    )

                return GemmaResponse(
                    ok=True,
                    content=content.strip(),
                    parsed_json=parsed,
                    model=self.model,
                )
            except requests.exceptions.ConnectionError:
                return GemmaResponse(
                    ok=False,
                    error_type="connection_error",
                    error_message="Could not connect to local Ollama at " + self.base_url,
                    model=self.model,
                )
            except requests.exceptions.Timeout:
                last_err = GemmaResponse(
                    ok=False,
                    error_type="timeout",
                    error_message="Local Ollama request timed out.",
                    model=self.model,
                )
                if attempt + 1 < attempts:
                    continue
                return last_err
            except Exception as exc:
                return GemmaResponse(
                    ok=False,
                    error_type="unexpected_error",
                    error_message=f"Ollama request failed ({type(exc).__name__}).",
                    model=self.model,
                )

        return last_err or GemmaResponse(
            ok=False,
            error_type="unexpected_error",
            error_message="Ollama request failed.",
            model=self.model,
        )


