import json
from pathlib import Path
import tempfile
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
                        {"choices": [{"message": {"content": text}}]},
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

    def test_write_json_uses_utf8_indentation_and_trailing_newline(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "nested" / "result.json"
            dflash_bench.write_json(path, {"message": "café", "items": [1, 2]})
            raw = path.read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            self.assertIn(b"\n  \"message\"", raw)
            self.assertEqual(json.loads(raw), {"message": "café", "items": [1, 2]})


if __name__ == "__main__":
    unittest.main()
