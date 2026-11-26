import os
from pathlib import Path
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parent


class HibanaLauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.install = self.root / "runtime"
        self.install.mkdir()
        self.env = {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HIBANA_HOME": str(self.install),
            "HIBANA_TEST_ROOT": str(self.root),
        }
        self.executable("flock", "exit 0")
        self.executable("tmux", """
case "$1" in
  new-session) touch "$HIBANA_TEST_ROOT/running"; printf "%s\\n" "3-bit copies: on (test)" "  loaded 24/48 layers (12s)" >> "${11}" ;;
  has-session) test -f "$HIBANA_TEST_ROOT/running" ;;
  display-message) [[ $4 == =hibana-flashnext-eval: ]] && cat "$HIBANA_TEST_ROOT/owner" ;;
  send-keys) [[ $3 == =hibana-flashnext-eval: ]] || exit 2; touch "$HIBANA_TEST_ROOT/stopped"; rm "$HIBANA_TEST_ROOT/running" ;;
  *) exit 2 ;;
esac
""")

    def executable(self, name, source):
        path = self.bin / name
        path.write_text("#!/bin/bash\n" + source + "\n")
        path.chmod(0o755)

    def run_launcher(self, *args):
        return subprocess.run(
            ["bash", str(REPO / "run-hibana.sh"), *args],
            env=self.env, text=True, capture_output=True, timeout=10,
        )

    def running(self, owner):
        (self.root / "running").touch()
        (self.root / "owner").write_text(str(owner))

    def test_unknown_profile_is_rejected(self):
        result = self.run_launcher("start", "fast")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nvfp4", result.stderr)

    def test_start_announces_loading_instead_of_reporting_stopped(self):
        runtime_bin = self.install / ".venv" / "bin"
        runtime_bin.mkdir(parents=True)
        for name in ("python", "hibana"):
            path = runtime_bin / name
            path.write_text("#!/bin/bash\nexit 0\n")
            path.chmod(0o755)
        self.executable("sleep", "exit 0")
        self.executable("curl", """
test -f "$HIBANA_TEST_ROOT/running" || exit 1
probe="$HIBANA_TEST_ROOT/health-probed"
test -f "$probe" && exit 0
touch "$probe"
exit 1
""")
        result = self.run_launcher("start", "w3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Avvio Hibana w3", result.stdout)
        self.assertNotIn("già fermo", result.stdout)
        self.assertIn("[##########----------] 24/48 layer", result.stdout)
        self.assertIn("Hibana w3 pronto", result.stdout)

    def test_down_is_idempotent(self):
        result = self.run_launcher("down")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_down_refuses_session_owned_by_other_installation(self):
        self.running(self.root / "other")
        result = self.run_launcher("down")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "stopped").exists())

    def test_down_refuses_busy_session_unless_forced(self):
        self.running(self.install)
        self.executable("curl", "printf '%s\\n' 'hibana_running 1' 'hibana_queued 0' 'hibana_prefilling 0'")
        result = self.run_launcher("down")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "stopped").exists())
        result = self.run_launcher("down", "--force")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root / "stopped").exists())


if __name__ == "__main__":
    unittest.main()
