import os
from pathlib import Path
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parent


class ClaudeHibanaTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.root),
            "TEST_ROOT": str(self.root),
            "ANTHROPIC_API_KEY": "ambient-credential",
            "CLAUDE_CODE_USE_VERTEX": "1",
        }
        self.stub("curl", """
url=${!#}
case "$url" in
  *:30004/*) test -f "$TEST_ROOT/local" || exit 7 ;;
  *:33004/*) test -f "$TEST_ROOT/tunneled" || exit 7 ;;
  *) exit 7 ;;
esac
case "$url" in
  */health) echo '{"status":"ok"}' ;;
  */v1/models)
    owner=hibana
    if [[ -f "$TEST_ROOT/wrong-owner" ]]; then owner=other; fi
    printf '{"data":[{"id":"RadixArk/Qwen3.8-Flash-Next-NVFP4","owned_by":"%s"}]}\\n' "$owner" ;;
esac
""")
        self.stub("ssh", """
printf '%s\\n' "$*" >> "$TEST_ROOT/ssh"
case " $* " in
  *" -O exit "*) rm "$TEST_ROOT/tunneled" ;;
  *) touch "$TEST_ROOT/tunneled" ;;
esac
""")
        self.stub("claude", """
test -z "${ANTHROPIC_API_KEY:-}" && test -z "${CLAUDE_CODE_USE_VERTEX:-}" || exit 95
printf '%s\\n' "$ANTHROPIC_BASE_URL" "$ANTHROPIC_AUTH_TOKEN" "$CLAUDE_CODE_MAX_CONTEXT_TOKENS" \
  "$CLAUDE_CONFIG_DIR" "$@" > "$TEST_ROOT/claude"
printf '%s\\n' "${CLAUDE_CODE_AUTO_MODE_SERVER:-}" "${CLAUDE_CODE_AUTO_MODE_MODEL:-}" > "$TEST_ROOT/classifier"
exit "${TEST_CLAUDE_STATUS:-0}"
""")

    def stub(self, name, code):
        path = self.bin / name
        path.write_text("#!/bin/bash\n" + code + "\n")
        path.chmod(0o755)

    def run_script(self, *args, input=""):
        return subprocess.run(
            ["bash", str(REPO / "run-claude-hibana.sh"), *args],
            input=input, env=self.env, capture_output=True, text=True, timeout=10,
        )

    def test_local_does_not_start_ssh_and_arguments_reach_claude(self):
        (self.root / "local").touch()
        result = self.run_script("--", "-p", "test prompt")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.root / "ssh").exists())
        self.assertEqual((self.root / "claude").read_text().splitlines(), [
            "http://127.0.0.1:30004", "local", "262144", str(self.root / ".claude-qwen-hibana"),
            "--model", "RadixArk/Qwen3.8-Flash-Next-NVFP4", "-p", "test prompt",
        ])

    def test_missing_local_prompts_and_closes_tunnel_when_claude_fails(self):
        self.env["TEST_CLAUDE_STATUS"] = "23"
        result = self.run_script(input="michele@192.0.2.10\n")
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertIn("IP", result.stderr)
        calls = (self.root / "ssh").read_text().splitlines()
        self.assertIn("127.0.0.1:33004:127.0.0.1:30004", calls[0])
        self.assertIn("michele@192.0.2.10", calls[0])
        self.assertIn("-O exit", calls[1])
        self.assertFalse((self.root / "tunneled").exists())
        self.assertIn("http://127.0.0.1:33004", (self.root / "claude").read_text())

    def test_rejects_non_hibana_server_and_closes_tunnel(self):
        (self.root / "wrong-owner").touch()
        result = self.run_script("--remote", "192.0.2.10")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "claude").exists())
        self.assertFalse((self.root / "tunneled").exists())

    def test_rejects_ssh_options_as_destination(self):
        result = self.run_script("--remote", "-oProxyCommand=test")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "ssh").exists())

    def test_auto_mode_uses_the_hibana_model_for_classification(self):
        result = self.run_script("--remote", "michele@192.0.2.10", "--", "--permission-mode", "auto")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "classifier").read_text().splitlines(), [
            "0", "RadixArk/Qwen3.8-Flash-Next-NVFP4",
        ])
        self.assertEqual((self.root / "claude").read_text().splitlines()[-2:], ["--permission-mode", "auto"])


if __name__ == "__main__":
    unittest.main()
