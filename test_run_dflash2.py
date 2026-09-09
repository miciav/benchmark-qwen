import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


SCRIPT = str(Path(__file__).with_name("run-dflash2.sh"))
IMAGE = "lmsysorg/sglang@sha256:00205b89f74691f76a0ffbd6846376d9323971930a5d59bf63a65dadc7d67927"
CONTAINER_ID = "sha256:fedcba9876543210"
ENVIRONMENT_CONTROLS = {
    "PORT",
    "MEM_FRACTION",
    "STARTUP_TIMEOUT",
    "POLL_INTERVAL",
    "REPEATS",
    "MAX_TOKENS",
    "REQUEST_TIMEOUT",
    "HF_CACHE",
    "LOG_FILE",
    "RESULTS_DIR",
    "FAILURES_DIR",
    "MIN_FREE_GIB",
    "DF_CALLS",
    "FAKE_CACHE_FREE_KIB",
    "FAKE_DOCKER_FREE_KIB",
    "FAKE_DOCKER_ROOT",
    "DOCKER_CALLS",
    "CURL_CALLS",
    "PYTHON_CALLS",
    "CONTAINER_STATE",
    "REAL_PYTHON",
    "FAKE_CONTAINER_EXISTS",
    "FAKE_CONTAINER_ID",
    "FAKE_CONTAINER_LABEL",
    "FAKE_RUNNING",
    "FAKE_IMAGE_EXISTS",
    "FAKE_DOCKER_PULL_SLEEP",
    "FAKE_PORT_STATUS",
    "FAKE_HEALTH_STATUS",
    "FAKE_CURL_SLEEP",
    "FAKE_DOCKER_LOGS",
    "FAKE_DOCKER_LOG_STATUS",
    "FAKE_MODELS_JSON",
    "FAKE_INSPECT_JSON",
}


class LauncherContractTests(unittest.TestCase):
    @staticmethod
    def _clean_environment(**overrides):
        env = os.environ.copy()
        for name in ENVIRONMENT_CONTROLS:
            env.pop(name, None)
        env.update(overrides)
        return env

    @staticmethod
    def _server_command(memory_fraction="0.80"):
        return [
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
            memory_fraction,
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
        ]

    @classmethod
    def _inspect_payload(cls, temp_path):
        return [
            {
                "Id": CONTAINER_ID,
                "Config": {
                    "Image": IMAGE,
                    "Entrypoint": None,
                    "Cmd": cls._server_command(),
                    "Labels": {"com.michele.benchmark": "qwen38-dflash2"},
                },
                "HostConfig": {
                    "Binds": [
                        f"{temp_path / 'huggingface'}:/root/.cache/huggingface"
                    ],
                    "IpcMode": "host",
                    "NetworkMode": "default",
                    "PortBindings": {
                        "30000/tcp": [
                            {"HostIp": "127.0.0.1", "HostPort": "8888"}
                        ]
                    },
                    "DeviceRequests": [
                        {
                            "Driver": "",
                            "Count": -1,
                            "DeviceIDs": None,
                            "Capabilities": [["gpu"]],
                            "Options": {},
                        }
                    ],
                },
                "State": {"Running": True},
            }
        ]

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
            '  "info --format") printf "%s\\n" "$FAKE_DOCKER_ROOT" ;;\n'
            "  *)\n"
            '    case "$1" in\n'
            "      inspect)\n"
            '        [ "${FAKE_CONTAINER_EXISTS:-0}" = 1 ] || [ -f "$CONTAINER_STATE" ] || exit 1\n'
            '        case "$*" in\n'
            '          *.Id*) printf "%s\\t%s\\n" "$FAKE_CONTAINER_ID" "$FAKE_CONTAINER_LABEL" ;;\n'
            '          *Config.Labels*) echo "${FAKE_CONTAINER_LABEL:-qwen38-dflash2}" ;;\n'
            '          *State.Running*) echo "${FAKE_RUNNING:-true}" ;;\n'
            '          *) printf "%s\\n" "$FAKE_INSPECT_JSON" ;;\n'
            "        esac\n"
            "        ;;\n"
            '      pull) if [ -n "${FAKE_DOCKER_PULL_SLEEP:-}" ]; then sleep "$FAKE_DOCKER_PULL_SLEEP"; fi ;;\n'
            '      logs) printf "%s\\n" "$FAKE_DOCKER_LOGS"; exit "$FAKE_DOCKER_LOG_STATUS" ;;\n'
            "    esac\n"
            "    ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        docker.chmod(0o755)

        disk_free = temp_path / "df"
        disk_free.write_text(
            "#!/bin/sh\n"
            'for path in "$@"; do :; done\n'
            'printf "%s\\n" "$path" >> "$DF_CALLS"\n'
            'if [ "$path" = "$HF_CACHE" ]; then available="$FAKE_CACHE_FREE_KIB"; '
            'else available="$FAKE_DOCKER_FREE_KIB"; fi\n'
            'printf "Filesystem 1024-blocks Used Available Capacity Mounted on\\n"\n'
            'printf "testfs 104857600 0 %s 0%% /test\\n" "$available"\n',
            encoding="utf-8",
        )
        disk_free.chmod(0o755)

        curl = temp_path / "curl"
        curl.write_text(
            "#!/bin/sh\n"
            'printf "CALL" >> "$CURL_CALLS"\n'
            'for arg in "$@"; do printf "\\t%s" "$arg" >> "$CURL_CALLS"; done\n'
            'printf "\\n" >> "$CURL_CALLS"\n'
            'if [ -n "${FAKE_CURL_SLEEP:-}" ]; then sleep "$FAKE_CURL_SLEEP"; fi\n'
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

        env = self._clean_environment(
            PATH=f"{temp_path}{os.pathsep}{os.environ['PATH']}",
            DOCKER_CALLS=str(docker_calls),
            CURL_CALLS=str(curl_calls),
            PYTHON_CALLS=str(python_calls),
            CONTAINER_STATE=str(container_state),
            HF_CACHE=str(temp_path / "huggingface"),
            LOG_FILE=str(temp_path / "sglang.log"),
            RESULTS_DIR=str(temp_path / "results"),
            DF_CALLS=str(temp_path / "df-calls"),
            FAKE_CACHE_FREE_KIB="83886080",
            FAKE_DOCKER_FREE_KIB="83886080",
            FAKE_DOCKER_ROOT=str(temp_path / "docker-storage"),
            STARTUP_TIMEOUT="2",
            POLL_INTERVAL="1",
            FAKE_CONTAINER_ID=CONTAINER_ID,
            FAKE_CONTAINER_LABEL="qwen38-dflash2",
            FAKE_DOCKER_LOGS=(
                "speculative_algorithm='DFLASH'\n"
                "Initialized DFLASH draft runner"
            ),
            FAKE_DOCKER_LOG_STATUS="0",
            FAKE_MODELS_JSON=json.dumps(
                {"data": [{"id": "qwen3.8-27b-dflash2"}]}
            ),
            FAKE_INSPECT_JSON=json.dumps(self._inspect_payload(temp_path)),
            REAL_PYTHON=sys.executable,
        )
        env.update(overrides)
        return env, docker_calls, curl_calls, python_calls

    @staticmethod
    def _calls(path):
        if not path.exists():
            return []
        return [line.split("\t")[1:] for line in path.read_text().splitlines()]

    def test_unknown_command_fails_without_docker(self):
        result = subprocess.run(
            [SCRIPT, "unknown"],
            env=self._clean_environment(),
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("start|test|status|logs|stop", result.stderr)

    def test_invalid_memory_fraction_fails_before_docker(self):
        env = self._clean_environment(MEM_FRACTION="1.5")
        result = subprocess.run(
            [SCRIPT, "start"], env=env, text=True, capture_output=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("MEM_FRACTION", result.stderr)

    def test_invalid_positive_integer_fails_before_docker(self):
        for variable, value in (
            ("PORT", "0"),
            ("PORT", "08"),
            ("REPEATS", "nope"),
        ):
            with self.subTest(variable=variable):
                env = self._clean_environment(**{variable: value})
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
            env = self._clean_environment(
                DOCKER_CALLS=str(calls),
                PATH=f"{temp}{os.pathsep}{os.environ['PATH']}",
            )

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
                    IMAGE,
                ]
                + self._server_command(),
            )
            self.assertIn(
                ["pull", IMAGE],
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

    def test_insufficient_disk_space_prevents_image_pull_and_container_run(self):
        for variable, path_name in (
            ("FAKE_CACHE_FREE_KIB", "huggingface"),
            ("FAKE_DOCKER_FREE_KIB", "docker-storage"),
        ):
            with self.subTest(filesystem=path_name), tempfile.TemporaryDirectory() as temp:
                temp_path = Path(temp)
                env, docker_calls, _, _ = self._fake_runtime(temp_path, **{variable: "72351744"})
                result = subprocess.run([SCRIPT, "start"], env=env, text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0, "69 GiB incorrectly passed disk preflight")
                self.assertIn(str(temp_path / path_name), result.stderr)
                self.assertIn("required=70", result.stderr)
                self.assertIn("available=69", result.stderr)
                self.assertFalse(any(call[0] in {"pull", "run"} for call in self._calls(docker_calls)))

    def test_disk_preflight_accepts_threshold_and_explicit_override(self):
        for override, available in ((None, "73400320"), ("71", "74448896")):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as temp:
                temp_path = Path(temp)
                env, _, _, _ = self._fake_runtime(temp_path, FAKE_CACHE_FREE_KIB=available, FAKE_DOCKER_FREE_KIB=available)
                if override is not None:
                    env["MIN_FREE_GIB"] = override
                result = subprocess.run([SCRIPT, "start"], env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue((temp_path / "df-calls").exists(), "no disk preflight was performed")
                self.assertEqual((temp_path / "df-calls").read_text().splitlines(), [env["HF_CACHE"], env["FAKE_DOCKER_ROOT"]])

    def test_invalid_disk_override_fails_before_docker_access(self):
        for value in ("0", "-1", "1.5", "abc", "07", ""):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temp:
                env, docker_calls, _, _ = self._fake_runtime(Path(temp), MIN_FREE_GIB=value)
                result = subprocess.run([SCRIPT, "start"], env=env, text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("MIN_FREE_GIB", result.stderr)
                self.assertEqual(self._calls(docker_calls), [])

    def test_higher_disk_override_prevents_download_at_default_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            env, docker_calls, _, _ = self._fake_runtime(
                Path(temp), MIN_FREE_GIB="71", FAKE_CACHE_FREE_KIB="73400320"
            )
            result = subprocess.run([SCRIPT, "start"], env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("required=71", result.stderr)
            self.assertIn("available=70", result.stderr)
            self.assertFalse(any(call[0] in {"pull", "run"} for call in self._calls(docker_calls)))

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

    def test_status_validates_dictionary_dflash_configuration_marker(self):
        for algorithm, expected_code in (("DFLASH", 0), ("NONE", 1)):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as temp:
                env, _, _, _ = self._fake_runtime(
                    Path(temp),
                    FAKE_CONTAINER_EXISTS="1",
                    FAKE_DOCKER_LOGS=(
                        f"server_args={{'speculative_algorithm': '{algorithm}'}}\n"
                        "Initialized DFLASH draft runner"
                    ),
                )
                result = subprocess.run(
                    [SCRIPT, "status"], env=env, text=True, capture_output=True
                )
                self.assertEqual(result.returncode, expected_code, result.stderr)

    def test_start_refuses_labeled_container_with_mismatched_configuration(self):
        mutations = (
            "image",
            "entrypoint",
            "target_model",
            "revision",
            "draft_revision",
            "memory",
            "draft_quantization",
            "draft_tokens",
            "cache_mount",
            "host_binding",
            "host_port",
            "ipc",
            "network_mode",
            "gpus",
        )
        for mutation in mutations:
            with (
                self.subTest(mutation=mutation),
                tempfile.TemporaryDirectory() as temp,
            ):
                temp_path = Path(temp)
                payload = copy.deepcopy(self._inspect_payload(temp_path))
                config = payload[0]
                if mutation == "image":
                    config["Config"]["Image"] = "lmsysorg/sglang:stale"
                elif mutation == "entrypoint":
                    config["Config"]["Entrypoint"] = ["/bin/false"]
                elif mutation in {
                    "target_model",
                    "revision",
                    "draft_revision",
                    "memory",
                    "draft_quantization",
                    "draft_tokens",
                }:
                    flag = {
                        "target_model": "--model-path",
                        "revision": "--revision",
                        "draft_revision": "--speculative-draft-model-revision",
                        "memory": "--mem-fraction-static",
                        "draft_quantization": "--speculative-draft-model-quantization",
                        "draft_tokens": "--speculative-num-draft-tokens",
                    }[mutation]
                    args = config["Config"]["Cmd"]
                    args[args.index(flag) + 1] = "wrong"
                elif mutation == "cache_mount":
                    config["HostConfig"]["Binds"] = [
                        "/tmp/wrong:/root/.cache/huggingface"
                    ]
                elif mutation == "host_binding":
                    config["HostConfig"]["PortBindings"]["30000/tcp"][0][
                        "HostIp"
                    ] = "0.0.0.0"
                elif mutation == "host_port":
                    config["HostConfig"]["PortBindings"]["30000/tcp"][0][
                        "HostPort"
                    ] = "9999"
                elif mutation == "ipc":
                    config["HostConfig"]["IpcMode"] = "private"
                elif mutation == "network_mode":
                    config["HostConfig"]["NetworkMode"] = "host"
                else:
                    config["HostConfig"]["DeviceRequests"] = []
                env, _, curl_calls, _ = self._fake_runtime(
                    temp_path,
                    FAKE_CONTAINER_EXISTS="1",
                    FAKE_INSPECT_JSON=json.dumps(payload),
                )

                result = subprocess.run(
                    [SCRIPT, "start"], env=env, text=True, capture_output=True
                )

                self.assertNotEqual(result.returncode, 0)
                self.assertIn("configuration", result.stderr)
                self.assertEqual(self._calls(curl_calls), [])

    def test_start_begins_readiness_deadline_after_preparation(self):
        with tempfile.TemporaryDirectory() as temp:
            env, _, _, _ = self._fake_runtime(
                Path(temp),
                FAKE_DOCKER_PULL_SLEEP="1.2",
                STARTUP_TIMEOUT="1",
            )

            result = subprocess.run(
                [SCRIPT, "start"],
                env=env,
                text=True,
                capture_output=True,
                timeout=4,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("DFlash2 ready", result.stdout)

    def test_status_accepts_docker_default_bridge_network(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            payload = self._inspect_payload(temp_path)
            # Docker 29.2.1 normalizes an omitted --network to "bridge".
            payload[0]["HostConfig"]["NetworkMode"] = "bridge"
            env, _, _, _ = self._fake_runtime(
                temp_path,
                FAKE_CONTAINER_EXISTS="1",
                FAKE_INSPECT_JSON=json.dumps(payload),
            )
            result = subprocess.run(
                [SCRIPT, "status"], env=env, text=True, capture_output=True
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("health: ready", result.stdout)
            self.assertIn("DFlash2: initialized", result.stdout)

    def test_status_bounds_a_blocking_health_request(self):
        with tempfile.TemporaryDirectory() as temp:
            env, _, curl_calls, _ = self._fake_runtime(
                Path(temp),
                FAKE_CONTAINER_EXISTS="1",
                FAKE_CURL_SLEEP="10",
                STARTUP_TIMEOUT="1",
            )

            started = time.monotonic()
            result = subprocess.run(
                [SCRIPT, "status"],
                env=env,
                text=True,
                capture_output=True,
                timeout=4,
            )
            elapsed = time.monotonic() - started

            self.assertNotEqual(result.returncode, 0)
            self.assertLess(elapsed, 3)
            curl_args = self._calls(curl_calls)[0]
            self.assertEqual(
                curl_args,
                [
                    "-fsS",
                    "--connect-timeout",
                    "1",
                    "--max-time",
                    "1",
                    "http://127.0.0.1:8888/health",
                ],
            )

    def test_readiness_rejects_failed_log_capture_without_accepting_stale_log(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            stale_log = temp_path / "sglang.log"
            stale_contents = (
                "speculative_algorithm='DFLASH'\n"
                "Initialized DFLASH draft runner\n"
            )
            stale_log.write_text(stale_contents, encoding="utf-8")
            env, _, _, _ = self._fake_runtime(
                temp_path,
                FAKE_CONTAINER_EXISTS="1",
                FAKE_DOCKER_LOG_STATUS="1",
            )

            result = subprocess.run(
                [SCRIPT, "status"], env=env, text=True, capture_output=True
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("container log", result.stderr)
            self.assertEqual(stale_log.read_text(encoding="utf-8"), stale_contents)
            self.assertEqual(list(temp_path.glob("sglang.log.tmp.*")), [])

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
            benchmark_calls = self._calls(python_calls)
            self.assertEqual(len(benchmark_calls), 1)
            self.assertEqual(benchmark_calls[0][-2], "--deployment-config")
            self.assertEqual(
                [benchmark_calls[0][:-2]],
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

    def test_failed_startup_preserves_current_logs_and_nonsecret_configuration(self):
        cases = (
            ("missing-config", {"FAKE_DOCKER_LOGS": "Initialized DFLASH draft runner"}, "configuration marker"),
            ("missing-init", {"FAKE_DOCKER_LOGS": "speculative_algorithm='DFLASH'"}, "draft runner marker"),
            ("capture-error", {"FAKE_DOCKER_LOG_STATUS": "1"}, "log capture failed"),
            ("startup-exit", {"FAKE_HEALTH_STATUS": "1", "FAKE_RUNNING": "false"}, "exited during startup"),
            ("startup-timeout", {"FAKE_HEALTH_STATUS": "1", "STARTUP_TIMEOUT": "1"}, "startup timed out"),
        )
        for label, overrides, message in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temp:
                temp_path = Path(temp)
                env, _, _, _ = self._fake_runtime(temp_path, **overrides)
                env["HF_TOKEN"] = "hf_private_test_value"
                env["SERVICE_API_KEY"] = "private-service-key"
                env["FAKE_DOCKER_LOGS"] += (
                    "\ncurrent-failure-evidence\nHF_TOKEN=hf_private_test_value"
                    "\nSERVICE_API_KEY=private-service-key"
                    "\nAuthorization: Bearer private-header-value"
                )
                stale_log = temp_path / "sglang.log"
                stale_log.write_text("old verified log\n")
                result = subprocess.run(
                    [SCRIPT, "start"], env=env, text=True, capture_output=True, timeout=5
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                failures = list((temp_path / "results" / "failures").glob("*"))
                self.assertEqual(len(failures), 1, "failure evidence was not archived")
                self.assertRegex(failures[0].name, r"^\d{8}T\d{6}")
                self.assertIn(str(failures[0]), result.stderr)
                saved_log = (failures[0] / "container.log").read_text()
                self.assertIn("current-failure-evidence", saved_log)
                self.assertNotIn("old verified log", saved_log)
                config = json.loads((failures[0] / "deployment.json").read_text())
                self.assertEqual(config["image"], IMAGE)
                self.assertEqual(config["server_args"], self._server_command())
                self.assertEqual(config["memory_fraction"], 0.8)
                failure = json.loads((failures[0] / "failure.json").read_text())
                self.assertIn(message, failure["reason"])
                self.assertEqual(failure["log_capture_status"], int(env["FAKE_DOCKER_LOG_STATUS"]))
                for path in failures[0].iterdir():
                    contents = path.read_text()
                    for secret in ("hf_private_test_value", "private-service-key", "private-header-value"):
                        self.assertNotIn(secret, contents)
                self.assertEqual(stale_log.read_text(), "old verified log\n")
                self.assertEqual(list(temp_path.glob("sglang.log.tmp.*")), [])

    def test_benchmark_receives_effective_memory_override_and_deployment_pins(self):
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            payload = self._inspect_payload(temp_path)
            payload[0]["Config"]["Cmd"] = self._server_command("0.90")
            env, _, _, python_calls = self._fake_runtime(
                temp_path, FAKE_CONTAINER_EXISTS="1", MEM_FRACTION="0.90",
                FAKE_INSPECT_JSON=json.dumps(payload), HF_TOKEN="hf_never_record_this",
            )
            result = subprocess.run([SCRIPT, "test"], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = self._calls(python_calls)[0]
            self.assertIn("--deployment-config", args, "effective deployment configuration was omitted")
            config = json.loads(args[args.index("--deployment-config") + 1])
            self.assertEqual(config["memory_fraction"], 0.9)
            self.assertEqual(config["image"], IMAGE)
            self.assertEqual(config["container_id"], CONTAINER_ID)
            self.assertEqual(config["server_args"], self._server_command("0.90"))
            self.assertIn("127.0.0.1:8888:30000", config["docker_args"])
            self.assertNotIn("hf_never_record_this", json.dumps(config))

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
            identity_check = next(
                index
                for index, call in enumerate(calls)
                if call[:2] == ["inspect", "--format"]
                and ".Id" in call[2]
                and "Config.Labels" in call[2]
            )
            removal = calls.index(["rm", "-f", CONTAINER_ID])
            self.assertLess(identity_check, removal)
            self.assertNotIn(["rm", "-f", "qwen38-dflash2-benchmark"], calls)

    def test_script_has_valid_bash_syntax(self):
        result = subprocess.run(
            ["bash", "-n", SCRIPT], text=True, capture_output=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)


class DocumentationTests(unittest.TestCase):
    def test_readme_documents_dflash2_operator_contract(self):
        readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
        dflash = readme.split("## DFlash2: esecuzione operativa", 1)[1].split(
            "\n## ", 1
        )[0]
        for command in ("start", "test", "status", "logs", "stop"):
            self.assertIn(f"./run-dflash2.sh {command}", dflash)
        for value in (
            "RadixArk/Qwen3.8-27B-NVFP4",
            "319f741cce68d7914884900c138a1fbb70a42f30",
            "maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal",
            "bd7a934213c47a9e7ef69eef36bb3325f47fd1f1",
            "40–65 GB",
            "results-dflash2/<timestamp>/",
            "MEM_FRACTION=0.80",
            "MEM_FRACTION=0.90",
            "18.67 tok/s",
            "16.72 tok/s",
            "speculative_algorithm='DFLASH'",
            "Initialized DFLASH draft runner",
            "60 tok/s",
        ):
            self.assertIn(value, dflash)
        self.assertRegex(dflash, r"(?i)server remains resident after `?test`?")
        self.assertRegex(
            dflash,
            r"(?i)0\.90.*(?:only|solo).*0\.80|0\.80.*(?:stable|stabile).*0\.90",
        )
        self.assertRegex(dflash, r"(?i)quality.*throughput|throughput.*quality")
        self.assertRegex(dflash, r"(?i)not results? DFlash2|non risultati DFlash2")


if __name__ == "__main__":
    unittest.main()
