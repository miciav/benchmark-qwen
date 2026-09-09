"""Pure response qualification and metric helpers for the DFlash benchmark."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from statistics import median
from typing import Any


def is_repetitive(text: str) -> bool:
    """Return whether a sufficiently long response has a repeated tail."""
    normalized = " ".join(text.split())
    if len(normalized) < 256:
        return False
    for width in (8, 16, 32, 64):
        tail = normalized[-width:]
        if tail and normalized.count(tail) >= 8:
            return True
    return False


def _positive_time(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be positive")
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def qualify_response(
    payload: dict,
    elapsed_s: float,
    *,
    ttft_s: float | None = None,
    generation_elapsed_s: float | None = None,
) -> dict:
    """Validate an API response and calculate end-to-end and decode rates.

    ``elapsed_s`` is total request time. Decode rate deliberately remains
    unavailable unless the caller supplies the server/stream-derived
    generation duration, preventing end-to-end timing from being mislabeled.
    """
    total_elapsed = _positive_time(elapsed_s, "elapsed time")
    if ttft_s is not None:
        _positive_time(ttft_s, "TTFT")
    if generation_elapsed_s is not None:
        generation_elapsed = _positive_time(
            generation_elapsed_s, "generation elapsed time"
        )
    else:
        generation_elapsed = None

    if not isinstance(payload, dict):
        raise ValueError("response payload required")
    usage = payload.get("usage") or {}
    if not isinstance(usage, dict):
        raise ValueError("usage object required")
    tokens = usage.get("completion_tokens")
    if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
        raise ValueError("positive completion_tokens required")
    choices = payload.get("choices") or []
    first_choice = choices[0] if choices else {}
    message = first_choice.get("message", {}) if isinstance(first_choice, dict) else {}
    content = message.get("content", "") if isinstance(message, dict) else ""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("non-empty generated content required")
    if is_repetitive(content):
        raise ValueError("repetitive generated content")

    return {
        "completion_tokens": tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        "elapsed_s": total_elapsed,
        "ttft_s": ttft_s,
        "generation_elapsed_s": generation_elapsed,
        "end_to_end_tok_s": tokens / total_elapsed,
        "decode_tok_s": (
            (tokens - 1) / generation_elapsed if generation_elapsed is not None else None
        ),
        "valid": True,
        "content": content,
    }


def summarize_runs(runs: list[dict]) -> dict:
    """Return median rates for a non-empty collection of valid qualified runs."""
    if not runs:
        raise ValueError("at least one run is required")
    if any(not isinstance(run, dict) or run.get("valid") is not True for run in runs):
        raise ValueError("all runs must be valid")
    end_to_end = [run.get("end_to_end_tok_s") for run in runs]
    if any(not isinstance(rate, (int, float)) or not isfinite(rate) or rate <= 0 for rate in end_to_end):
        raise ValueError("all runs require a positive end-to-end rate")
    decode = [run.get("decode_tok_s") for run in runs if run.get("decode_tok_s") is not None]
    if any(not isinstance(rate, (int, float)) or not isfinite(rate) or rate <= 0 for rate in decode):
        raise ValueError("decode rates must be positive")
    if decode and len(decode) != len(runs):
        raise ValueError("all runs must provide decode rates")
    return {
        "runs": len(runs),
        "median_end_to_end_tok_s": median(end_to_end),
        "median_decode_tok_s": median(decode) if decode else None,
    }


def write_json(path: Path, value: object) -> None:
    """Write indented UTF-8 JSON, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
