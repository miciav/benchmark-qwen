import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest


SCRIPT = str(Path(__file__).with_name("run-claude-dflash2.sh"))


class ClaudeDFlashLauncherTests(unittest.TestCase):
    @staticmethod
    def _runtime(temp_path, claude_status="0", **overrides):
        launcher_calls = temp_path / "launcher-calls"
        claude_args = temp_path / "claude-args"
        claude_env = temp_path / "claude-env"

        launcher = temp_path / "run-dflash2.sh"
        launcher.write_text(
            "#!/bin/sh\n"
            'printf "%s\\t%s\\n" "${PORT-}" "$*" >> "$LAUNCHER_CALLS"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o755)

        claude = temp_path / "claude"
        claude.write_text(
            "#!/bin/sh\n"
            'printf "%s\\n" "$@" > "$CLAUDE_ARGS_FILE"\n'
            'env > "$CLAUDE_ENV_FILE"\n'
            'if [ -n "${FAKE_CLAUDE_SLEEP:-}" ]; then exec sleep "$FAKE_CLAUDE_SLEEP"; fi\n'
            'exit "$FAKE_CLAUDE_STATUS"\n',
            encoding="utf-8",
        )
        claude.chmod(0o755)

        env = os.environ.copy()
        for name in (
            "PORT",
            "QWEN_CLAUDE_PORT",
            "QWEN_CLAUDE_CONTEXT_TOKENS",
            "QWEN_CLAUDE_MAX_OUTPUT_TOKENS",
            "QWEN_CLAUDE_EFFORT",
            "QWEN_CLAUDE_CONFIG_DIR",
            "QWEN_API_KEY",
            "DFLASH_LAUNCHER",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_MODEL",
            "ANTHROPIC_DEFAULT_MODEL",
            "ANTHROPIC_DEFAULT_FABLE_MODEL",
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            "ANTHROPIC_SMALL_FAST_MODEL",
            "CLAUDE_CODE_SUBAGENT_MODEL",
            "CLAUDE_CODE_SUBAGENT_MODEL_FORCE",
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
            "CLAUDE_CODE_EFFORT_LEVEL",
            "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
            "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE",
            "DISABLE_COMPACT",
            "CLAUDE_CODE_USE_MANTLE",
            "CLAUDE_CODE_USE_ANTHROPIC_AWS",
            "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
            "CLAUDE_CODE_USE_GATEWAY",
            "CLAUDE_CONFIG_DIR",
        ):
            env.pop(name, None)
        env.update(
            {
                "PATH": f"{temp_path}{os.pathsep}{os.environ['PATH']}",
                "HOME": str(temp_path / "home"),
                "DFLASH_LAUNCHER": str(launcher),
                "LAUNCHER_CALLS": str(launcher_calls),
                "CLAUDE_ARGS_FILE": str(claude_args),
                "CLAUDE_ENV_FILE": str(claude_env),
                "FAKE_CLAUDE_STATUS": claude_status,
            }
        )
        env.update(overrides)
        return env, launcher_calls, claude_args, claude_env

    @staticmethod
    def _read_env(path):
        return dict(
            line.split("=", 1)
            for line in path.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )

    def test_default_launch_uses_native_context_and_claude_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, claude_args, claude_env = self._runtime(
                temp_path,
                CLAUDE_CODE_AUTO_COMPACT_WINDOW="106496",
                CLAUDE_AUTOCOMPACT_PCT_OVERRIDE="50",
                CLAUDE_CODE_MAX_OUTPUT_TOKENS="8192",
                CLAUDE_CODE_EFFORT_LEVEL="high",
                DISABLE_COMPACT="1",
                CLAUDE_CODE_USE_MANTLE="1",
                CLAUDE_CODE_USE_ANTHROPIC_AWS="1",
                CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD="1",
                CLAUDE_CODE_USE_GATEWAY="1",
            )

            result = subprocess.run(
                ["bash", SCRIPT, "--", "--continue"],
                env=env,
                text=True,
                capture_output=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(launcher_calls.read_text().splitlines(), ["8888\tstart"])
            self.assertEqual(claude_args.read_text().splitlines(), ["--continue"])
            child = self._read_env(claude_env)
            model = "qwen3.8-27b-dflash2"
            self.assertEqual(child["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8888")
            self.assertEqual(child["ANTHROPIC_API_KEY"], "local-qwen-key")
            self.assertEqual(child["ANTHROPIC_AUTH_TOKEN"], "local-qwen-key")
            for name in (
                "ANTHROPIC_MODEL",
                "ANTHROPIC_DEFAULT_MODEL",
                "ANTHROPIC_DEFAULT_FABLE_MODEL",
                "ANTHROPIC_DEFAULT_OPUS_MODEL",
                "ANTHROPIC_DEFAULT_SONNET_MODEL",
                "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                "CLAUDE_CODE_SUBAGENT_MODEL",
            ):
                self.assertEqual(child[name], model, name)
            self.assertEqual(child["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "262144")
            self.assertEqual(child["CLAUDE_CODE_EFFORT_LEVEL"], "medium")
            self.assertEqual(child["CLAUDE_CODE_SUBAGENT_MODEL_FORCE"], "1")
            self.assertEqual(
                child["CLAUDE_CONFIG_DIR"], str(temp_path / "home/.claude-qwen-dflash2")
            )
            for name in (
                "ANTHROPIC_SMALL_FAST_MODEL",
                "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
                "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE",
                "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
                "DISABLE_COMPACT",
                "CLAUDE_CODE_USE_MANTLE",
                "CLAUDE_CODE_USE_ANTHROPIC_AWS",
                "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
                "CLAUDE_CODE_USE_GATEWAY",
            ):
                self.assertNotIn(name, child, name)

    def test_explicit_port_context_and_output_overrides_reach_claude(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, _, claude_env = self._runtime(
                temp_path,
                QWEN_CLAUDE_PORT="9000",
                QWEN_CLAUDE_CONTEXT_TOKENS="200000",
                QWEN_CLAUDE_MAX_OUTPUT_TOKENS="16384",
                QWEN_CLAUDE_EFFORT="low",
            )

            result = subprocess.run(
                ["bash", SCRIPT], env=env, text=True, capture_output=True
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(launcher_calls.read_text().splitlines(), ["9000\tstart"])
            child = self._read_env(claude_env)
            self.assertEqual(child["ANTHROPIC_BASE_URL"], "http://127.0.0.1:9000")
            self.assertEqual(child["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "200000")
            self.assertEqual(child["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "16384")
            self.assertEqual(child["CLAUDE_CODE_EFFORT_LEVEL"], "low")

    def test_cleanup_stops_server_and_preserves_claude_exit_status(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, _, _ = self._runtime(temp_path, claude_status="7")

            result = subprocess.run(
                ["bash", SCRIPT, "--cleanup"], env=env, text=True, capture_output=True
            )

            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertEqual(
                launcher_calls.read_text().splitlines(), ["8888\tstart", "8888\tstop"]
            )

    def test_server_only_does_not_launch_claude(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, claude_args, claude_env = self._runtime(temp_path)

            result = subprocess.run(
                ["bash", SCRIPT, "--server-only"],
                env=env,
                text=True,
                capture_output=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(launcher_calls.read_text().splitlines(), ["8888\tstart"])
            self.assertFalse(claude_args.exists())
            self.assertFalse(claude_env.exists())

    def test_sigterm_cleans_up_and_returns_signal_status(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, claude_args, _ = self._runtime(
                temp_path, FAKE_CLAUDE_SLEEP="30"
            )
            process = subprocess.Popen(
                ["bash", SCRIPT, "--cleanup"],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            deadline = time.monotonic() + 3
            while not claude_args.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(claude_args.exists(), "fake Claude did not start")

            process.terminate()
            _, stderr = process.communicate(timeout=3)

            self.assertEqual(process.returncode, 143, stderr)
            self.assertEqual(
                launcher_calls.read_text().splitlines(), ["8888\tstart", "8888\tstop"]
            )

    def test_sigint_cleans_up_without_leaving_claude_running(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, claude_args, _ = self._runtime(
                temp_path, FAKE_CLAUDE_SLEEP="30"
            )
            process = subprocess.Popen(
                ["bash", SCRIPT, "--cleanup"],
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            deadline = time.monotonic() + 3
            while not claude_args.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(claude_args.exists(), "fake Claude did not start")

            process.send_signal(signal.SIGINT)
            _, stderr = process.communicate(timeout=3)

            self.assertEqual(process.returncode, 130, stderr)
            self.assertEqual(
                launcher_calls.read_text().splitlines(), ["8888\tstart", "8888\tstop"]
            )

    def test_launcher_subcommand_is_forwarded_without_starting_claude(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, claude_args, _ = self._runtime(temp_path)

            result = subprocess.run(
                [SCRIPT, "stop"], env=env, capture_output=True, text=True, timeout=60
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                launcher_calls.read_text(encoding="utf-8").splitlines(),
                ["8888\tstop"],
            )
            self.assertFalse(claude_args.exists(), "claude non deve essere avviato")

    def test_subcommand_after_double_dash_reaches_claude(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, claude_args, _ = self._runtime(temp_path)

            result = subprocess.run(
                [SCRIPT, "--", "stop", "abc123"],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                launcher_calls.read_text(encoding="utf-8").splitlines(),
                ["8888\tstart"],
            )
            self.assertEqual(
                claude_args.read_text(encoding="utf-8").splitlines(),
                ["stop", "abc123"],
            )

    def test_invalid_token_budget_fails_before_server_start(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, _, _ = self._runtime(
                temp_path,
                QWEN_CLAUDE_CONTEXT_TOKENS="262145",
                QWEN_CLAUDE_MAX_OUTPUT_TOKENS="262145",
            )

            result = subprocess.run(
                ["bash", SCRIPT], env=env, text=True, capture_output=True
            )

            self.assertEqual(result.returncode, 2)
            self.assertIn("token", result.stderr.lower())
            self.assertFalse(launcher_calls.exists())

    def test_unsupported_effort_fails_before_server_start(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, launcher_calls, _, _ = self._runtime(
                temp_path, QWEN_CLAUDE_EFFORT="high"
            )

            result = subprocess.run(
                ["bash", SCRIPT], env=env, text=True, capture_output=True
            )

            self.assertEqual(result.returncode, 2)
            self.assertIn("effort", result.stderr.lower())
            self.assertFalse(launcher_calls.exists())

    def test_oversized_numeric_values_fail_before_server_start(self):
        for variable in (
            "QWEN_CLAUDE_PORT",
            "QWEN_CLAUDE_CONTEXT_TOKENS",
            "QWEN_CLAUDE_MAX_OUTPUT_TOKENS",
        ):
            with self.subTest(variable=variable), tempfile.TemporaryDirectory() as temp:
                temp_path = Path(temp)
                env, launcher_calls, _, _ = self._runtime(
                    temp_path, **{variable: "9" * 80}
                )

                result = subprocess.run(
                    ["bash", SCRIPT], env=env, text=True, capture_output=True
                )

                self.assertEqual(result.returncode, 2)
                self.assertFalse(launcher_calls.exists())


if __name__ == "__main__":
    unittest.main()
