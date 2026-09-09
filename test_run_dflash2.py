import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = str(Path(__file__).with_name("run-dflash2.sh"))


class LauncherContractTests(unittest.TestCase):
    def _fake_runtime(self, temp_path, **overrides):
        docker_calls = temp_path / "docker-calls"
        curl_calls = temp_path / "curl-calls"
        python_calls = temp_path / "python-calls"
        container_state = temp_path / "container-exists"
        docker = temp_path / "docker"
        docker.write_text(
            "#!/bin/sh\n"
            'printf "CALL" >> "$DOCKER_CALLS"\n'
            'for arg in "$@"; do printf "\\t%s" "$arg" >> "$DOCKER_CALLS"; done\n'
            'printf "\\n" >> "$DOCKER_CALLS"\n'
            'case "$1 $2" in\n'
            '  "container inspect")\n'
            '    [ "${FAKE_CONTAINER_EXISTS:-0}" = 1 ] || [ -f "$CONTAINER_STATE" ]\n'
            "    ;;\n"
            '  "image inspect") [ "${FAKE_IMAGE_EXISTS:-0}" = 1 ] ;;\n'
            '  "run -d") touch "$CONTAINER_STATE"; echo fake-container-id ;;\n'
            '  "rm -f") rm -f "$CONTAINER_STATE" ;;\n'
            '  "info --format") echo \"{\\\"nvidia\\\":{}}\" ;;\n'
            "  *)\n"
            '    case "$1" in\n'
            "      inspect)\n"
            '        case "$*" in\n'
            '          *Config.Labels*) echo "${FAKE_CONTAINER_LABEL:-qwen38-dflash2}" ;;\n'
            '          *State.Running*) echo "${FAKE_RUNNING:-true}" ;;\n'
            "        esac\n"
            "        ;;\n"
            "      pull) exit 0 ;;\n"
            '      logs) printf "%s\\n" "$FAKE_DOCKER_LOGS" ;;\n'
            "    esac\n"
            "    ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        docker.chmod(0o755)

        curl = temp_path / "curl"
        curl.write_text(
            "#!/bin/sh\n"
            'printf "CALL" >> "$CURL_CALLS"\n'
            'for arg in "$@"; do printf "\\t%s" "$arg" >> "$CURL_CALLS"; done\n'
            'printf "\\n" >> "$CURL_CALLS"\n'
            'for url in "$@"; do :; done\n'
            'case "$url" in\n'
            '  */health) exit "${FAKE_HEALTH_STATUS:-0}" ;;\n'
            '  */v1/models) printf "%s\\n" "$FAKE_MODELS_JSON" ;;\n'
            "esac\n",
            encoding="utf-8",
        )
        curl.chmod(0o755)

        python = temp_path / "python3"
        python.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = - ]; then exit "${FAKE_PORT_STATUS:-0}"; fi\n'
            'if [ "$1" = -c ]; then exec "$REAL_PYTHON" "$@"; fi\n'
            'printf "CALL" >> "$PYTHON_CALLS"\n'
            'for arg in "$@"; do printf "\\t%s" "$arg" >> "$PYTHON_CALLS"; done\n'
            'printf "\\n" >> "$PYTHON_CALLS"\n',
            encoding="utf-8",
        )
        python.chmod(0o755)

        env = {
            **os.environ,
            "PATH": f"{temp_path}{os.pathsep}{os.environ['PATH']}",
            "DOCKER_CALLS": str(docker_calls),
            "CURL_CALLS": str(curl_calls),
            "PYTHON_CALLS": str(python_calls),
            "CONTAINER_STATE": str(container_state),
            "HF_CACHE": str(temp_path / "huggingface"),
            "LOG_FILE": str(temp_path / "sglang.log"),
            "RESULTS_DIR": str(temp_path / "results"),
            "STARTUP_TIMEOUT": "2",
            "FAKE_DOCKER_LOGS": (
                "speculative_algorithm='DFLASH'\n"
                "Initialized DFLASH draft runner"
            ),
            "FAKE_MODELS_JSON": json.dumps(
                {"data": [{"id": "qwen3.8-27b-dflash2"}]}
            ),
            "REAL_PYTHON": sys.executable,
        }
        env.update(overrides)
        return env, docker_calls, curl_calls, python_calls

    @staticmethod
    def _calls(path):
        if not path.exists():
            return []
        return [line.split("\t")[1:] for line in path.read_text().splitlines()]

    def test_unknown_command_fails_without_docker(self):
        result = subprocess.run([SCRIPT, "unknown"], text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("start|test|status|logs|stop", result.stderr)

    def test_invalid_memory_fraction_fails_before_docker(self):
        env = {**os.environ, "MEM_FRACTION": "1.5"}
        result = subprocess.run(
            [SCRIPT, "start"], env=env, text=True, capture_output=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MEM_FRACTION", result.stderr)

    def test_invalid_positive_integer_fails_before_docker(self):
        for variable, value in (("PORT", "0"), ("REPEATS", "nope")):
            with self.subTest(variable=variable):
                env = {**os.environ, variable: value}
                result = subprocess.run(
                    [SCRIPT, "start"], env=env, text=True, capture_output=True
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(variable, result.stderr)

    def test_stop_refuses_conflicting_named_container(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            calls = temp_path / "docker-calls"
            docker = temp_path / "docker"
            docker.write_text(
                "#!/bin/sh\n"
                'printf "%s\\n" "$*" >> "$DOCKER_CALLS"\n'
                'if [ "$1 $2" = "container inspect" ]; then exit 0; fi\n'
                'if [ "$1" = "inspect" ]; then echo "someone-else"; exit 0; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            docker.chmod(0o755)
            env = {
                **os.environ,
                "DOCKER_CALLS": str(calls),
                "PATH": f"{temp}{os.pathsep}{os.environ['PATH']}",
            }

            result = subprocess.run(
                [SCRIPT, "stop"], env=env, text=True, capture_output=True
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("label", result.stderr)
            self.assertNotIn("rm -f", calls.read_text(encoding="utf-8"))

    def test_start_launches_pinned_stack_and_verifies_readiness(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, docker_calls, curl_calls, _ = self._fake_runtime(temp_path)

            result = subprocess.run(
                [SCRIPT, "start"], env=env, text=True, capture_output=True
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            calls = self._calls(docker_calls)
            run = next(call for call in calls if call[:2] == ["run", "-d"])
            self.assertEqual(
                run,
                [
                    "run",
                    "-d",
                    "--name",
                    "qwen38-dflash2-benchmark",
                    "--label",
                    "com.michele.benchmark=qwen38-dflash2",
                    "--gpus",
                    "all",
                    "--ipc=host",
                    "-p",
                    "127.0.0.1:8888:30000",
                    "-v",
                    f"{temp_path / 'huggingface'}:/root/.cache/huggingface",
                    "lmsysorg/sglang@sha256:00205b89f74691f76a0ffbd6846376d9323971930a5d59bf63a65dadc7d67927",
                    "python3",
                    "-m",
                    "sglang.launch_server",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "30000",
                    "--model-path",
                    "RadixArk/Qwen3.8-27B-NVFP4",
                    "--revision",
                    "319f741cce68d7914884900c138a1fbb70a42f30",
                    "--served-model-name",
                    "qwen3.8-27b-dflash2",
                    "--trust-remote-code",
                    "--context-length",
                    "262144",
                    "--mem-fraction-static",
                    "0.80",
                    "--attention-backend",
                    "flashinfer",
                    "--chunked-prefill-size",
                    "8192",
                    "--kv-cache-dtype",
                    "bf16",
                    "--reasoning-parser",
                    "qwen3",
                    "--tool-call-parser",
                    "qwen3_coder",
                    "--speculative-algorithm",
                    "DFLASH",
                    "--speculative-draft-model-path",
                    "maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal",
                    "--speculative-draft-model-revision",
                    "bd7a934213c47a9e7ef69eef36bb3325f47fd1f1",
                    "--speculative-draft-model-quantization",
                    "modelopt_fp4",
                    "--speculative-num-draft-tokens",
                    "8",
                    "--max-running-requests",
                    "4",
                    "--disable-prefill-cuda-graph",
                ],
            )
            self.assertIn(
                [
                    "pull",
                    "lmsysorg/sglang@sha256:00205b89f74691f76a0ffbd6846376d9323971930a5d59bf63a65dadc7d67927",
                ],
                calls,
            )
            urls = [arg for call in self._calls(curl_calls) for arg in call]
            self.assertIn("http://127.0.0.1:8888/health", urls)
            self.assertIn("http://127.0.0.1:8888/v1/models", urls)
            self.assertIn("DFlash2 ready", result.stdout)
            self.assertIn(
                "Initialized DFLASH draft runner",
                (temp_path / "sglang.log").read_text(encoding="utf-8"),
            )

    def test_start_refuses_occupied_port_before_running_container(self):
        with tempfile.TemporaryDirectory() as temp:
            env, docker_calls, _, _ = self._fake_runtime(
                Path(temp), FAKE_PORT_STATUS="1"
            )

            result = subprocess.run(
                [SCRIPT, "start"], env=env, text=True, capture_output=True
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("PORT", result.stderr)
            self.assertFalse(
                any(call[:2] == ["run", "-d"] for call in self._calls(docker_calls))
            )

    def test_start_fails_when_dflash_log_marker_is_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            env, _, _, _ = self._fake_runtime(
                Path(temp), FAKE_DOCKER_LOGS="ordinary server startup"
            )

            result = subprocess.run(
                [SCRIPT, "start"], env=env, text=True, capture_output=True
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("DFLASH", result.stderr)

    def test_test_invokes_benchmark_client_with_defaults(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            env, _, _, python_calls = self._fake_runtime(
                temp_path, FAKE_CONTAINER_EXISTS="1"
            )

            result = subprocess.run(
                [SCRIPT, "test"], env=env, text=True, capture_output=True
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                self._calls(python_calls),
                [
                    [
                        str(Path(SCRIPT).with_name("dflash_bench.py")),
                        "--base-url",
                        "http://127.0.0.1:8888",
                        "--model",
                        "qwen3.8-27b-dflash2",
                        "--repeats",
                        "3",
                        "--max-tokens",
                        "512",
                        "--timeout",
                        "600",
                        "--results",
                        str(temp_path / "results"),
                    ]
                ],
            )

    def test_stop_removes_owned_container(self):
        with tempfile.TemporaryDirectory() as temp:
            env, docker_calls, _, _ = self._fake_runtime(
                Path(temp), FAKE_CONTAINER_EXISTS="1"
            )

            result = subprocess.run(
                [SCRIPT, "stop"], env=env, text=True, capture_output=True
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            calls = self._calls(docker_calls)
            label_check = next(
                index
                for index, call in enumerate(calls)
                if call[:2] == ["inspect", "--format"]
                and "Config.Labels" in call[2]
            )
            removal = calls.index(["rm", "-f", "qwen38-dflash2-benchmark"])
            self.assertLess(label_check, removal)

    def test_script_has_valid_bash_syntax(self):
        result = subprocess.run(
            ["bash", "-n", SCRIPT], text=True, capture_output=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
