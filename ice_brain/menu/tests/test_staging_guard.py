import json
from pathlib import Path
import subprocess
import sys
import unittest


GUARD = Path(__file__).resolve().parents[2] / "deploy" / "check_staging.py"


class StagingGuardTests(unittest.TestCase):
    def run_guard(self, deployments, *targets):
        return subprocess.run(
            [sys.executable, str(GUARD), *targets],
            input=json.dumps({"items": deployments}), text=True, capture_output=True,
        )

    def test_running_menu_does_not_block_stopped_targets(self):
        result = self.run_guard([
            {"metadata": {"name": "menu"}, "spec": {"replicas": 1}},
            {"metadata": {"name": "moe-chat"}, "spec": {"replicas": 0}},
        ], "moe-chat")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_each_target_must_be_fully_stopped(self):
        for name in ("comfyui", "ollama", "webui"):
            with self.subTest(name=name):
                result = self.run_guard([
                    {"metadata": {"name": name}, "spec": {"replicas": 0},
                     "status": {"replicas": 1}},
                ], "comfyui", "ollama", "webui")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stderr)

    def test_empty_target_list_is_rejected(self):
        result = self.run_guard([])
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
