import json
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from pathlib import Path
import tempfile
import threading
import time
import unittest

import dflash_bench


class MetricTests(unittest.TestCase):
    def _payload(self, text="def add(a, b):\n    return a + b"):
        return {
            "choices": [{"message": {"content": text}}],
            "usage": {"completion_tokens": 120, "prompt_tokens": 40},
        }

    def test_qualify_response_uses_server_completion_tokens_for_end_to_end_rate(self):
        run = dflash_bench.qualify_response(self._payload(), 2.0)
        self.assertEqual(run["completion_tokens"], 120)
        self.assertEqual(run["end_to_end_tok_s"], 60.0)
        self.assertIsNone(run["decode_tok_s"])
        self.assertTrue(run["valid"])

    def test_qualify_response_computes_decode_rate_from_generation_elapsed(self):
        run = dflash_bench.qualify_response(
            self._payload(), 2.0, generation_elapsed_s=1.5
        )
        self.assertAlmostEqual(run["decode_tok_s"], 119 / 1.5)

    def test_qualify_response_rejects_missing_usage(self):
        payload = {"choices": [{"message": {"content": "valid text"}}]}
        with self.assertRaisesRegex(ValueError, "completion_tokens"):
            dflash_bench.qualify_response(payload, 1.0)

    def test_qualify_response_rejects_empty_or_repetitive_output(self):
        for text in ("", "abc123 " * 200):
            with self.subTest(text=text[:10]):
                with self.assertRaises(ValueError):
                    dflash_bench.qualify_response(
                        {
                            "choices": [{"message": {"content": text}}],
                            "usage": {"completion_tokens": 120},
                        },
                        2.0,
                    )

    def test_summarize_runs_returns_medians(self):
        runs = [
            {"valid": True, "end_to_end_tok_s": 10.0, "decode_tok_s": 12.0},
            {"valid": True, "end_to_end_tok_s": 20.0, "decode_tok_s": 22.0},
            {"valid": True, "end_to_end_tok_s": 30.0, "decode_tok_s": 32.0},
        ]
        summary = dflash_bench.summarize_runs(runs)
        self.assertEqual(summary["runs"], 3)
        self.assertEqual(summary["median_end_to_end_tok_s"], 20.0)
        self.assertEqual(summary["median_decode_tok_s"], 22.0)

    def test_summarize_runs_rejects_empty_or_invalid_runs(self):
        with self.assertRaises(ValueError):
            dflash_bench.summarize_runs([])
        with self.assertRaises(ValueError):
            dflash_bench.summarize_runs([{"valid": False}])
        with self.assertRaisesRegex(ValueError, "end-to-end"):
            dflash_bench.summarize_runs(
                [{"valid": True, "end_to_end_tok_s": True, "decode_tok_s": 2.0}]
            )

    def test_write_json_uses_utf8_indentation_and_trailing_newline(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "nested" / "result.json"
            dflash_bench.write_json(path, {"message": "café", "items": [1, 2]})
            raw = path.read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            self.assertIn(b"\n  \"message\"", raw)
            self.assertEqual(json.loads(raw), {"message": "café", "items": [1, 2]})


class HttpBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.config_seen = []
        self.failure_mode = None
        self.failure_request = 2
        self.output_dir = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                body = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
                )
                request_number = len(owner.requests) + 1
                existing_runs = sorted(
                    path.name for path in owner.output_dir.glob("run-*.json")
                )
                owner.config_seen.append((owner.output_dir / "config.json").exists())
                owner.requests.append((body, existing_runs))

                if request_number == owner.failure_request and owner.failure_mode in {
                    "trickle", "stall"
                }:
                    prefix = (
                        b'data: {"choices":[{"index":0,"delta":{"content":"partial code"}}]}\n\n'
                        b'data: {"unfinished":'
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        if owner.failure_mode == "stall":
                            time.sleep(0.6)
                        self.wfile.write(prefix)
                        self.wfile.flush()
                        if owner.failure_mode == "trickle":
                            for _ in range(20):
                                time.sleep(0.1)
                                self.wfile.write(b" ")
                                self.wfile.flush()
                        else:
                            time.sleep(2)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    self.close_connection = True
                    return

                code = (
                    "```python\n"
                    "class IntervalSet:\n"
                    '    """An immutable normalized interval set."""\n'
                    "    def __contains__(self, value: int) -> bool:\n"
                    "        return False\n"
                    "```"
                )
                events = [
                    {
                        "id": f"chatcmpl-{request_number}",
                        "object": "chat.completion.chunk",
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": f"chatcmpl-{request_number}",
                        "object": "chat.completion.chunk",
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"reasoning_content": "Plan intervals."},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": f"chatcmpl-{request_number}",
                        "object": "chat.completion.chunk",
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": code[:40]},
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": f"chatcmpl-{request_number}",
                        "object": "chat.completion.chunk",
                        "model": "test-model",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": code[40:]},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                    {
                        "id": f"chatcmpl-{request_number}",
                        "object": "chat.completion.chunk",
                        "model": "test-model",
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 20,
                            "completion_tokens": 10 + request_number,
                            "total_tokens": 30 + request_number,
                        },
                    },
                ]
                terminal = True
                if request_number == owner.failure_request and owner.failure_mode == "interrupted":
                    events = events[:-1]
                    terminal = False
                elif request_number == owner.failure_request and owner.failure_mode == "malformed":
                    events = events[:2]
                    terminal = False
                elif request_number == owner.failure_request and owner.failure_mode == "missing_usage":
                    events = events[:-1]
                elif request_number == owner.failure_request and owner.failure_mode == "quality":
                    events[2]["choices"][0]["delta"]["content"] = ""
                    events[3]["choices"][0]["delta"]["content"] = ""

                frames = "".join(
                    f"data: {json.dumps(event)}\n\n" for event in events
                )
                if request_number == owner.failure_request and owner.failure_mode == "malformed":
                    frames += 'data: {"broken"\n\n'
                if terminal:
                    frames += "data: [DONE]\n\n"
                encoded = frames.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                for frame in encoded.splitlines(keepends=True):
                    self.wfile.write(frame)
                    self.wfile.flush()
                    time.sleep(0.001)

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_run_benchmark_streams_warmup_and_persists_measured_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            self.output_dir = Path(temp)
            base_url = f"http://127.0.0.1:{self.server.server_port}"

            summary = dflash_bench.run_benchmark(
                base_url, "test-model", 3, 64, self.output_dir
            )

            self.assertEqual(len(self.requests), 4)
            self.assertFalse((self.output_dir / "warmup-error.json").exists())
            self.assertTrue((self.output_dir / "config.json").exists())
            self.assertEqual(self.config_seen, [True, True, True, True])
            for body, _ in self.requests:
                self.assertIs(body["stream"], True)
                self.assertEqual(body["stream_options"], {"include_usage": True})
                self.assertEqual(
                    body["chat_template_kwargs"], {"enable_thinking": False}
                )
                self.assertEqual(body["model"], "test-model")
                self.assertEqual(body["temperature"], 0)
                self.assertEqual(
                    body["messages"],
                    [
                        {
                            "role": "system",
                            "content": "You are a precise coding assistant.",
                        },
                        {"role": "user", "content": dflash_bench.BENCHMARK_PROMPT},
                    ],
                )
            self.assertEqual(self.requests[0][0]["max_tokens"], 128)
            self.assertEqual(
                [request[0]["max_tokens"] for request in self.requests[1:]],
                [64, 64, 64],
            )
            self.assertEqual(self.requests[1][1], [])
            self.assertEqual(self.requests[2][1], ["run-01.json"])
            self.assertEqual(
                self.requests[3][1], ["run-01.json", "run-02.json"]
            )

            run_paths = [
                self.output_dir / f"run-{number:02d}.json"
                for number in range(1, 4)
            ]
            runs = [json.loads(path.read_text(encoding="utf-8")) for path in run_paths]
            for run in runs:
                self.assertGreaterEqual(len(run["events"]), 6)
                self.assertTrue(run["terminal_received"])
                self.assertTrue(run["events"][-1]["terminal"])
                self.assertEqual(run["events"][-1]["raw"], "data: [DONE]\n\n")
                self.assertEqual(
                    run["response"]["choices"][0]["message"]["role"], "assistant"
                )
                self.assertIn(
                    "class IntervalSet",
                    run["response"]["choices"][0]["message"]["content"],
                )
                self.assertGreater(run["timings"]["ttft_s"], 0)
                self.assertEqual(
                    run["timings"]["ttft_s"], run["events"][1]["elapsed_s"]
                )
                self.assertLess(
                    run["timings"]["ttft_s"], run["events"][2]["elapsed_s"]
                )
                self.assertGreater(run["timings"]["generation_elapsed_s"], 0)
                tokens = run["response"]["usage"]["completion_tokens"]
                self.assertEqual(
                    run["metrics"]["end_to_end_tok_s"],
                    tokens / run["timings"]["total_elapsed_s"],
                )
                self.assertEqual(
                    run["metrics"]["decode_tok_s"],
                    (tokens - 1) / run["timings"]["generation_elapsed_s"],
                )

            saved_summary = json.loads(
                (self.output_dir / "summary.json").read_text(encoding="utf-8")
            )
            expected_rates = sorted(
                run["metrics"]["end_to_end_tok_s"] for run in runs
            )
            self.assertEqual(
                saved_summary["median_end_to_end_tok_s"], expected_rates[1]
            )
            self.assertEqual(summary, saved_summary)

    def _assert_failed_run_is_persisted(self, mode, message, terminal):
        self.failure_mode = mode
        with tempfile.TemporaryDirectory() as temp:
            self.output_dir = Path(temp)
            base_url = f"http://127.0.0.1:{self.server.server_port}"

            with self.assertRaisesRegex(ValueError, message):
                dflash_bench.run_benchmark(
                    base_url, "test-model", 1, 64, self.output_dir
                )

            artifact = json.loads(
                (self.output_dir / "run-01.json").read_text(encoding="utf-8")
            )
            self.assertEqual(artifact["status"], "error")
            self.assertRegex(artifact["error"], message)
            self.assertIs(artifact["terminal_received"], terminal)
            self.assertGreater(len(artifact["events"]), 0)
            self.assertIn("raw", artifact["events"][0])
            self.assertGreater(artifact["timings"]["total_elapsed_s"], 0)
            self.assertFalse((self.output_dir / "summary.json").exists())
            return artifact

    def test_interrupted_stream_persists_partial_frames_and_missing_terminal(self):
        self._assert_failed_run_is_persisted(
            "interrupted", r"before \[DONE\]", False
        )

    def test_malformed_event_persists_exact_raw_frame_and_parse_error(self):
        artifact = self._assert_failed_run_is_persisted(
            "malformed", "Expecting.*delimiter", False
        )
        malformed = artifact["events"][-1]
        self.assertEqual(malformed["raw"], 'data: {"broken"\n\n')
        self.assertIn("parse_error", malformed)
        self.assertNotIn("data", malformed)

    def test_missing_usage_persists_complete_stream_before_quality_error(self):
        artifact = self._assert_failed_run_is_persisted(
            "missing_usage", "completion_tokens", True
        )
        self.assertTrue(artifact["events"][-1]["terminal"])

    def test_quality_failure_persists_normalized_response_and_complete_stream(self):
        artifact = self._assert_failed_run_is_persisted(
            "quality", "non-empty generated content", True
        )
        self.assertEqual(
            artifact["response"]["choices"][0]["message"]["content"], ""
        )

    def _assert_deadline_preserves_evidence(self, mode):
        self.failure_mode = mode
        with tempfile.TemporaryDirectory() as temp:
            self.output_dir = Path(temp)
            output = io.StringIO()
            started = time.monotonic()
            with redirect_stdout(output), redirect_stderr(output):
                status = dflash_bench.main([
                    "--base-url", f"http://127.0.0.1:{self.server.server_port}",
                    "--repeats", "1", "--timeout", "1", "--results", temp,
                ])
            elapsed = time.monotonic() - started
            self.assertEqual(status, 1)
            self.assertLess(elapsed, 1.4, output.getvalue())
            self.assertIn("whole-request deadline", output.getvalue())
            artifact = json.loads(next(Path(temp).glob("*/run-01.json")).read_text())
            self.assertEqual(artifact["response"]["choices"][0]["message"]["content"], "partial code")
            self.assertFalse(artifact["terminal_received"])
            self.assertFalse(artifact["events"][-1]["complete"])
            self.assertTrue(artifact["events"][-1]["raw"].startswith('data: {"unfinished":'))
            self.assertIn("raw_base64", artifact["events"][-1])
            self.assertGreater(artifact["timings"]["ttft_s"], 0)
            self.assertGreaterEqual(artifact["timings"]["total_elapsed_s"], 0.95)
            self.assertLess(artifact["timings"]["total_elapsed_s"], 1.3)

    def test_whole_request_deadline_interrupts_slow_trickling(self):
        self._assert_deadline_preserves_evidence("trickle")

    def test_whole_request_deadline_interrupts_stalled_partial_line(self):
        self._assert_deadline_preserves_evidence("stall")

    def test_failed_warmup_preserves_stream_and_quality_failure_evidence(self):
        self.failure_request = 1
        for mode, message, terminal in (
            ("malformed", "Expecting.*delimiter", False),
            ("quality", "non-empty generated content", True),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                self.failure_mode = mode
                self.requests.clear()
                self.output_dir = Path(temp)
                with self.assertRaisesRegex(ValueError, message):
                    dflash_bench.run_benchmark(
                        f"http://127.0.0.1:{self.server.server_port}",
                        "test-model", 1, 64, self.output_dir,
                    )
                path = self.output_dir / "warmup-error.json"
                self.assertTrue(path.exists(), "failed warmup evidence was discarded")
                artifact = json.loads(path.read_text())
                self.assertEqual(artifact["stage"], "warmup")
                self.assertEqual(artifact["status"], "error")
                self.assertIs(artifact["terminal_received"], terminal)
                self.assertTrue(artifact["events"])
                self.assertIn("raw_base64", artifact["events"][-1])
                self.assertGreater(artifact["timings"]["total_elapsed_s"], 0)
                self.assertEqual(len(self.requests), 1)
                self.assertFalse(list(self.output_dir.glob("run-*.json")))
                self.assertFalse((self.output_dir / "summary.json").exists())

    def test_cli_persists_explicit_deployment_metadata_in_benchmark_config(self):
        deployment = {
            "image": "sglang@sha256:fixed-image",
            "container_id": "owned-container-id",
            "memory_fraction": 0.9,
            "server_args": ["--revision", "target-pin", "--speculative-draft-model-revision", "draft-pin", "--mem-fraction-static", "0.90"],
            "docker_args": ["--gpus", "all", "--ipc=host"],
        }
        with tempfile.TemporaryDirectory() as temp:
            self.output_dir = Path(temp)
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(output):
                try:
                    status = dflash_bench.main([
                        "--base-url", f"http://127.0.0.1:{self.server.server_port}",
                        "--repeats", "1", "--results", temp,
                        "--deployment-config", json.dumps(deployment),
                    ])
                except SystemExit as error:
                    status = error.code
            self.assertEqual(status, 0, output.getvalue())
            config = json.loads(next(Path(temp).glob("*/config.json")).read_text())
            self.assertEqual(config["deployment"], deployment)


if __name__ == "__main__":
    unittest.main()
