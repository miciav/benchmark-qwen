"""Contratto minimo dei launcher Flash-Next: argomenti docker e env Claude."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).parent
SERVER = str(HERE / "run-flashnext.sh")
WRAPPER = str(HERE / "run-claude-flashnext.sh")

FAKE_DOCKER = """#!/usr/bin/env bash
printf '%s\\0' "$@" >> "$DOCKER_CALLS"
case "$1" in
  inspect)
    [[ "$*" == *State.Running* ]] && { echo true; exit 0; }
    exit 1 ;;
  info|image|pull) exit 0 ;;
  run)
    if [[ "$*" == *snapshot_download* ]]; then
      mkdir -p "$FAKE_DOWNLOAD_DIR"
      rm -f "$FAKE_DOWNLOAD_DIR"/*.safetensors
      for i in $(seq 1 206); do : > "$FAKE_DOWNLOAD_DIR/model-$i.safetensors"; done
      exit 0
    fi
    echo sha256:deadbeef; exit 0 ;;
  logs) echo "Q4X_FP8 ACTIVE: lm_head"; echo "speculative_algorithm='NEXTN'"; exit 0 ;;
esac
exit 0
"""

FAKE_CURL = """#!/usr/bin/env bash
out=""
prev=""
for arg in "$@"; do
  [[ "$prev" == "-o" ]] && out="$arg"
  prev="$arg"
  case "$arg" in
    */v1/models) echo '{"data": [{"id": "qwen3.8-flash-next"}]}'; exit 0 ;;
    *install-3.8flash.sh) printf '%s\\0' "$arg" >> "$DOCKER_CALLS" ;;
  esac
done
if [[ -n "$out" ]]; then cp "$FAKE_INSTALLER" "$out"; fi
exit 0
"""

# L'installer finto crea cio' che quello vero produce: patch e tabella HashK.
FAKE_CURL_INSTALLER = """#!/usr/bin/env bash
mkdir -p "$FAKE_REPO/patches"
printf 'Q4X_FP8\\nSGLANG_QWEN4_PLE_OFF\\n' > "$FAKE_REPO/patches/qwen4_exp_nvfp4.py"
touch "$FAKE_REPO/patches/flash_fwd.py" "$FAKE_REPO/patches/qwen_sparse_attn_backend.py" \\
      "$FAKE_REPO/patches/sparse_attn.py" "$FAKE_REPO/ple_hashk_R4.pt"
"""

FAKE_CLAUDE = """#!/usr/bin/env bash
python3 -c 'import json, os, sys; json.dump(dict(os.environ), open(os.environ["CLAUDE_ENV_DUMP"], "w"))'
"""


class FlashNextLauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.installer = self.tmp / "fake-installer.sh"
        self.installer.write_text(FAKE_CURL_INSTALLER)
        for name, body in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL), ("claude", FAKE_CLAUDE)):
            script = self.bin / name
            script.write_text(body)
            script.chmod(0o755)
        self.calls = self.tmp / "docker-calls"

        self.snapshot = self.tmp / "hf/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/abc"
        self.snapshot.mkdir(parents=True)
        for index in range(206):
            (self.snapshot / f"model-{index:05d}.safetensors").touch()

        self.repo = self.tmp / "flashnext-one-spark"
        (self.repo / "patches").mkdir(parents=True)
        for patch in ("flash_fwd.py", "qwen_sparse_attn_backend.py", "sparse_attn.py"):
            (self.repo / "patches" / patch).touch()
        (self.repo / "patches" / "qwen4_exp_nvfp4.py").write_text(
            "Q4X_FP8 targets\nSGLANG_QWEN4_PLE_OFF\n"
        )
        (self.repo / "ple_hashk_R4.pt").touch()

    def _env(self, **overrides):
        env = dict(os.environ)
        env.update(
            PATH=f"{self.bin}:{env['PATH']}",
            DOCKER_CALLS=str(self.calls),
            HF_CACHE=str(self.tmp / "hf"),
            FLASHNEXT_REPO=str(self.repo),
            PORT="18899",
            STARTUP_TIMEOUT="30",
            POLL_INTERVAL="1",
            FAKE_DOWNLOAD_DIR=str(self.snapshot),
            FAKE_INSTALLER=str(self.installer),
            FAKE_REPO=str(self.repo),
            FLASHNEXT_WORK=str(self.tmp / "work"),
        )
        env.update(overrides)
        return env

    def _start(self, **overrides):
        result = subprocess.run(
            [SERVER, "start"], env=self._env(**overrides),
            capture_output=True, text=True, timeout=120,
        )
        return result

    def _docker_run_args(self):
        calls = self.calls.read_bytes().decode().split("\0")
        start = calls.index("run")
        return calls[start:]

    def test_start_pins_loopback_port_and_flash_next_flags(self):
        result = self._start()
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self._docker_run_args()
        self.assertIn("127.0.0.1:18899:30000", args)
        self.assertIn("RadixArk/Qwen3.8-Flash-Next-NVFP4", args)
        self.assertIn("qwen3.8-flash-next", args)
        self.assertIn("--language-only", args)
        self.assertIn("NEXTN", args)
        self.assertIn("SGLANG_QWEN4_PLE_HASHK=/patches/ple_hashk_R4.pt", args)
        self.assertIn("200000", args)
        self.assertIn(
            '{"enable_thinking": true, "reasoning_effort": "medium"}', args
        )

    def test_ple_off_mode_uses_larger_context(self):
        self.assertEqual(self._start(MODE="2").returncode, 0)
        args = self._docker_run_args()
        self.assertIn("SGLANG_QWEN4_PLE_OFF=1", args)
        self.assertIn("256000", args)
        self.assertNotIn("200000", args)

    def test_missing_hashk_artifact_runs_the_pinned_installer(self):
        (self.repo / "ple_hashk_R4.pt").unlink()
        result = self._start()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls.read_bytes().decode()
        self.assertIn("2dee9f3ba6ef00d5b46411ba5cb1fae047d77015/install-3.8flash.sh", calls)
        self.assertTrue((self.repo / "ple_hashk_R4.pt").exists())

    def test_setup_can_be_disabled(self):
        (self.repo / "ple_hashk_R4.pt").unlink()
        result = self._start(FLASHNEXT_SETUP="0")
        self.assertEqual(result.returncode, 1)
        self.assertIn("run-flashnext.sh setup", result.stderr)
        self.assertNotIn("install-3.8flash.sh", self.calls.read_bytes().decode())

    def test_incomplete_checkpoint_downloads_then_starts(self):
        next((self.tmp / "hf/hub").rglob("*.safetensors")).unlink()
        result = self._start()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls.read_bytes().decode()
        self.assertIn("snapshot_download", calls)
        self.assertIn("RadixArk/Qwen3.8-Flash-Next-NVFP4", calls)
        self.assertEqual(len(list(self.snapshot.glob("*.safetensors"))), 206)

    def test_download_can_be_disabled(self):
        next((self.tmp / "hf/hub").rglob("*.safetensors")).unlink()
        result = self._start(FLASHNEXT_DOWNLOAD="0")
        self.assertEqual(result.returncode, 1)
        self.assertIn("205/206", result.stderr)
        self.assertIn("run-flashnext.sh download", result.stderr)
        self.assertNotIn("snapshot_download", self.calls.read_bytes().decode())

    def test_wrapper_points_claude_at_the_flash_next_server(self):
        dump = self.tmp / "claude-env.json"
        result = subprocess.run(
            [WRAPPER, "--", "--version"],
            env=self._env(CLAUDE_ENV_DUMP=str(dump), QWEN_CLAUDE_PORT="18899"),
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        child = json.loads(dump.read_text())
        self.assertEqual(child["ANTHROPIC_MODEL"], "qwen3.8-flash-next")
        self.assertEqual(child["ANTHROPIC_BASE_URL"], "http://127.0.0.1:18899")
        self.assertEqual(child["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "200000")
        self.assertTrue(child["CLAUDE_CONFIG_DIR"].endswith(".claude-qwen-flashnext"))
        self.assertIn("qwen3.8-flash-next", self._docker_run_args())


if __name__ == "__main__":
    unittest.main()
