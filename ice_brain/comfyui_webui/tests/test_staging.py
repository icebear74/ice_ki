import os
from pathlib import Path
import subprocess
import tempfile
import unittest


APP = Path(__file__).resolve().parents[1]


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        scripts = {
            "hostname": "echo ice-nas",
            "findmnt": "echo /mnt/data",
            "stat": """case "$*" in *'%u:%g'*) echo 10001:10001;; *) echo 770;; esac""",
            "install": ":",
            "curl": ":",
            "df": "printf 'Filesystem 1024-blocks Used Available Capacity Mounted\\ntest 999999999 0 999999999 0 /\\n'",
            "nvidia-smi": "echo Tesla-P100",
            "docker": """
case "$*" in
  'info --format '*) echo "$TEST_DIR" ;;
  'image inspect '*) echo sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ;;
esac
""",
            "kubectl": """
printf '%s\\n' "$*" >> "$CALLS"
case "$*" in
  *'get deployments -o json')
    if [ "${ACTIVE_DEPLOYMENT:-}" = yes ]; then
      echo '{"items":[{"metadata":{"name":"comfyui"},"spec":{"replicas":0},"status":{"replicas":1}}]}'
    elif [ "${ACTIVE_DEPLOYMENT:-}" = menu ]; then
      echo '{"items":[{"metadata":{"name":"menu"},"spec":{"replicas":1}},{"metadata":{"name":"ollama"},"spec":{"replicas":0}}]}'
    else echo '{"items":[]}'; fi ;;
  'get node ice-nas -o '*hostname*) echo ice-nas ;;
  'get node ice-nas -o '*allocatable*) echo 2 ;;
  'apply -f '*) cp "$3" "$APPLIED" ;;
esac
""",
        }
        for name, script in scripts.items():
            path = self.directory / name
            path.write_text("#!/bin/sh\nset -e\n" + script + "\n")
            path.chmod(0o755)
        self.env = {
            **os.environ, "PATH": f"{self.directory}:{os.environ['PATH']}",
            "STAGE_ONLY": "1", "ICE_NAMESPACE": "ice-brain",
            "TEST_DIR": str(self.directory), "CALLS": str(self.directory / "calls"),
            "APPLIED": str(self.directory / "manifest"),
        }

    def run_deploy(self, **overrides):
        return subprocess.run(
            ["bash", str(APP / "deploy.sh"), "registry.local:5000", "ice-nas"],
            env={**self.env, **overrides}, capture_output=True, text=True,
        )

    def test_stages_all_image_services_with_shared_storage(self):
        result = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = (self.directory / "manifest").read_text()
        self.assertEqual(manifest.count("replicas: 0"), 3)
        self.assertNotIn("replicas: 1", manifest)
        self.assertNotIn("nodePort:", manifest)
        self.assertNotIn("namespace: comfyui-webui", manifest)
        self.assertIn("namespace: ice-brain", manifest)
        for directory in ("shared/models", "shared/models/ollama", "images/input", "images/data"):
            self.assertIn("path: /mnt/data/ice-brain/" + directory, manifest)
        calls = (self.directory / "calls").read_text()
        self.assertNotIn("rollout status", calls)
        self.assertNotIn("smoke_test.py", calls)

    def test_does_not_interrupt_a_pod_that_is_still_terminating(self):
        result = self.run_deploy(ACTIVE_DEPLOYMENT="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to stage", result.stderr)
        self.assertFalse((self.directory / "manifest").exists())

    def test_running_menu_does_not_block_image_staging(self):
        result = self.run_deploy(ACTIVE_DEPLOYMENT="menu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(" scale ", (self.directory / "calls").read_text())


if __name__ == "__main__":
    unittest.main()
