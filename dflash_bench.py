"""Streamed HTTP benchmark client and response metrics for DFlash."""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from statistics import median
import signal
import sys
import time
from typing import Any
from urllib.request import Request, urlopen


BENCHMARK_PROMPT = """Write a complete Python implementation of an immutable interval set supporting
union, intersection, difference, membership, and normalization. Include type
hints, docstrings, complexity notes, and executable unittest tests. Return only
one Python code block."""
SYSTEM_PROMPT = "You are a precise coding assistant."
DEFAULT_TIMEOUT_S = 600


class CompletionEvidenceError(ValueError):
    """A completion failure carrying the response evidence captured so far."""

    def __init__(self, message: str, evidence: dict):
        super().__init__(message)
        self.evidence = evidence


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
    if any(
        not isinstance(rate, (int, float))
        or isinstance(rate, bool)
        or not isfinite(rate)
        or rate <= 0
        for rate in end_to_end
    ):
        raise ValueError("all runs require a positive end-to-end rate")
    decode = [
        run.get("decode_tok_s")
        for run in runs
        if run.get("decode_tok_s") is not None
    ]
    if any(
        not isinstance(rate, (int, float))
        or isinstance(rate, bool)
        or not isfinite(rate)
        or rate <= 0
        for rate in decode
    ):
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


@contextmanager
def _request_deadline(timeout_s: float):
    """Interrupt even a blocked HTTP read on the Linux CLI's main thread."""
    def expired(signum, frame):
        raise TimeoutError(f"whole-request deadline exceeded after {timeout_s:g}s")

    previous_handler = signal.signal(signal.SIGALRM, expired)
    started = time.monotonic()
    previous_timer = signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0]:
            remaining = max(0.000001, previous_timer[0] - (time.monotonic() - started))
            signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])


def request_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: int,
) -> tuple[dict, float]:
    """Request one streamed completion and return its normalized response and time.

    The returned response has private ``_benchmark_events`` and
    ``_benchmark_timings`` fields so callers can preserve the full parsed SSE
    evidence without using event count as a token estimate.
    """
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Accept": "text/event-stream", "Content-Type": "application/json"},
        method="POST",
    )

    started = time.monotonic()
    frames: list[dict] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    response_id = None
    response_model = model
    finish_reason = None
    usage = None
    ttft_s = None
    saw_done = False

    def snapshot() -> tuple[dict, float]:
        total_elapsed_s = time.monotonic() - started
        generation_elapsed_s = (
            total_elapsed_s - ttft_s if ttft_s is not None else None
        )
        normalized = {
            "id": response_id,
            "object": "chat.completion",
            "model": response_model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "".join(content_parts),
                        "reasoning_content": "".join(reasoning_parts),
                    },
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
            "_benchmark_events": frames,
            "_benchmark_timings": {
                "total_elapsed_s": total_elapsed_s,
                "ttft_s": ttft_s,
                "generation_elapsed_s": generation_elapsed_s,
            },
            "_benchmark_terminal_received": saw_done,
        }
        return normalized, total_elapsed_s

    def evidence_error(error: Exception) -> CompletionEvidenceError:
        payload, _ = snapshot()
        response, events, timings, terminal_received = _captured_response(payload)
        return CompletionEvidenceError(
            str(error),
            {
                "response": response,
                "events": events,
                "timings": timings,
                "terminal_received": terminal_received,
            },
        )

    def record_frame(raw: bytes, *, complete: bool = True) -> bool:
        nonlocal response_id, response_model, finish_reason, usage, ttft_s

        event_elapsed_s = time.monotonic() - started
        record = {
            "elapsed_s": event_elapsed_s,
            "raw": raw.decode("utf-8", errors="replace"),
            "raw_base64": base64.b64encode(raw).decode("ascii"),
            "complete": complete,
            "terminal": False,
        }
        frames.append(record)
        if not complete:
            return False

        try:
            decoded = raw.decode("utf-8")
            data_lines = [
                line[5:].lstrip()
                for line in decoded.splitlines()
                if line.startswith("data:")
            ]
            if not data_lines:
                return False
            data_text = "\n".join(data_lines)
            record["data_text"] = data_text
            if data_text == "[DONE]":
                record["terminal"] = True
                return True
            event = json.loads(data_text)
            if not isinstance(event, dict):
                raise ValueError("SSE event must contain a JSON object")
            record["data"] = event

            response_id = event.get("id", response_id)
            response_model = event.get("model", response_model)
            if event.get("usage") is not None:
                usage = event["usage"]

            choices = event.get("choices", [])
            if not isinstance(choices, list):
                raise ValueError("SSE choices must be a list")
            for choice in choices:
                if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    raise ValueError("SSE choice delta must be an object")
                content = delta.get("content")
                reasoning = delta.get("reasoning_content")
                if content is not None and not isinstance(content, str):
                    raise ValueError("assistant content delta must be text")
                if reasoning is not None and not isinstance(reasoning, str):
                    raise ValueError("assistant reasoning delta must be text")
                if ttft_s is None and (content or reasoning):
                    ttft_s = event_elapsed_s
                if content:
                    content_parts.append(content)
                if reasoning:
                    reasoning_parts.append(reasoning)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
        except Exception as error:
            record["parse_error"] = f"{type(error).__name__}: {error}"
            raise
        return False

    raw_frame = bytearray()
    try:
        with _request_deadline(timeout_s), urlopen(request, timeout=timeout_s) as response:
            try:
                line_start = 0
                while not saw_done:
                    # read1 returns available bytes, including unfinished lines.
                    # readline can retain those bytes internally until it times out.
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    raw_frame.extend(chunk)
                    while (newline := raw_frame.find(b"\n", line_start)) >= 0:
                        line_end = newline + 1
                        raw_line = raw_frame[line_start:line_end]
                        if raw_line.rstrip(b"\r\n"):
                            line_start = line_end
                            continue
                        complete_frame = bytes(raw_frame[:line_end])
                        del raw_frame[:line_end]
                        line_start = 0
                        if record_frame(complete_frame):
                            saw_done = True
                            raw_frame.clear()
                            break
            finally:
                if raw_frame:
                    record_frame(bytes(raw_frame), complete=False)
                    raw_frame.clear()
    except CompletionEvidenceError:
        raise
    except Exception as error:
        raise evidence_error(error) from error

    payload, total_elapsed_s = snapshot()
    if not saw_done:
        error = ValueError("stream ended before [DONE]")
        raise evidence_error(error) from error
    if ttft_s is None:
        error = ValueError("stream contained no non-empty assistant delta")
        raise evidence_error(error) from error
    if payload["_benchmark_timings"]["generation_elapsed_s"] <= 0:
        error = ValueError("generation elapsed time must be positive")
        raise evidence_error(error) from error
    return payload, total_elapsed_s


def _captured_response(payload: dict) -> tuple[dict, list[dict], dict, bool]:
    response = {
        key: value for key, value in payload.items() if not key.startswith("_benchmark_")
    }
    return (
        response,
        payload.get("_benchmark_events", []),
        payload.get("_benchmark_timings", {}),
        payload.get("_benchmark_terminal_received", False),
    )


def run_benchmark(
    base_url: str,
    model: str,
    repeats: int,
    max_tokens: int,
    output_dir: Path,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    deployment_config: dict | None = None,
) -> dict:
    """Warm the endpoint, persist measured runs, and return their summary."""
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    if (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or max_tokens <= 0
    ):
        raise ValueError("max_tokens must be a positive integer")
    if (
        not isinstance(timeout_s, int)
        or isinstance(timeout_s, bool)
        or timeout_s <= 0
    ):
        raise ValueError("timeout must be a positive integer")

    output_dir = Path(output_dir)
    config = {
        "base_url": base_url,
        "model": model,
        "repeats": repeats,
        "max_tokens": max_tokens,
        "timeout_s": timeout_s,
        "prompt": BENCHMARK_PROMPT,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "deployment": deployment_config,
    }
    write_json(output_dir / "config.json", config)

    warmup_evidence = {}
    try:
        warmup, warmup_elapsed_s = request_completion(
            base_url, model, BENCHMARK_PROMPT, 128, timeout_s
        )
        response, events, timings, terminal = _captured_response(warmup)
        warmup_evidence = {
            "response": response, "events": events, "timings": timings,
            "terminal_received": terminal,
        }
        qualify_response(
            response,
            warmup_elapsed_s,
            ttft_s=timings.get("ttft_s"),
            generation_elapsed_s=timings.get("generation_elapsed_s"),
        )
    except (OSError, ValueError) as error:
        if isinstance(error, CompletionEvidenceError):
            warmup_evidence = error.evidence
        write_json(output_dir / "warmup-error.json", {
            "stage": "warmup", "status": "error", "error": str(error),
            "metrics": None, **warmup_evidence,
        })
        raise

    runs = []
    for number in range(1, repeats + 1):
        try:
            payload, elapsed_s = request_completion(
                base_url, model, BENCHMARK_PROMPT, max_tokens, timeout_s
            )
        except CompletionEvidenceError as error:
            write_json(
                output_dir / f"run-{number:02d}.json",
                {
                    "run": number,
                    "status": "error",
                    "error": str(error),
                    "metrics": None,
                    **error.evidence,
                },
            )
            raise

        response, events, timings, terminal_received = _captured_response(payload)
        try:
            metrics = qualify_response(
                response,
                elapsed_s,
                ttft_s=timings.get("ttft_s"),
                generation_elapsed_s=timings.get("generation_elapsed_s"),
            )
        except ValueError as error:
            write_json(
                output_dir / f"run-{number:02d}.json",
                {
                    "run": number,
                    "status": "error",
                    "error": str(error),
                    "response": response,
                    "events": events,
                    "timings": timings,
                    "terminal_received": terminal_received,
                    "metrics": None,
                },
            )
            raise
        write_json(
            output_dir / f"run-{number:02d}.json",
            {
                "run": number,
                "status": "ok",
                "error": None,
                "response": response,
                "events": events,
                "timings": timings,
                "terminal_received": terminal_received,
                "metrics": metrics,
            },
        )
        runs.append(metrics)

    summary = summarize_runs(runs)
    summary["run_metrics"] = runs
    write_json(output_dir / "summary.json", summary)
    return summary


def _positive_cli_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark a DFlash chat endpoint")
    parser.add_argument("--base-url", default="http://127.0.0.1:8888")
    parser.add_argument("--model", default="qwen3.8-27b-dflash2")
    parser.add_argument("--repeats", type=_positive_cli_integer, default=3)
    parser.add_argument("--max-tokens", type=_positive_cli_integer, default=512)
    parser.add_argument(
        "--timeout", type=_positive_cli_integer, default=DEFAULT_TIMEOUT_S
    )
    parser.add_argument("--results", type=Path, default=Path("results-dflash2"))
    parser.add_argument(
        "--deployment-config", type=json.loads,
        help="non-secret deployment JSON supplied by run-dflash2.sh",
    )
    args = parser.parse_args(argv)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = args.results / timestamp
    try:
        summary = run_benchmark(
            args.base_url,
            args.model,
            args.repeats,
            args.max_tokens,
            output_dir,
            timeout_s=args.timeout,
            deployment_config=args.deployment_config,
        )
    except (OSError, ValueError) as error:
        print(f"benchmark failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"results": str(output_dir), **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
