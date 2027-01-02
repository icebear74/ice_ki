import os
from pathlib import Path
import subprocess
import tempfile
import unittest


APP = Path(__file__).resolve().parents[1]


class DeployTests(unittest.TestCase):
    def test_local_storage_is_pinned_to_the_build_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name, script in {
                "hostname": "echo ice-nas",
                "findmnt": "echo /mnt/data",
                "stat": "echo 10001:10001",
                "install": ":",
                "sudo": ":",
                "curl": ":",
                "docker": ":",
            }.items():
                file = directory / name
                file.write_text("#!/bin/sh\n" + script + "\n")
                file.chmod(0o755)
            manifest = directory / "manifest.yaml"
            result = subprocess.run(
                ["bash", str(APP / "build-and-push.sh"), "registry.local:5000", str(manifest)],
                env={**os.environ, "PATH": f"{directory}:{os.environ['PATH']}"},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            text = manifest.read_text()
            self.assertIn("path: /mnt/data/ice-brain/3d", text)
            self.assertIn("kubernetes.io/hostname: ice-nas", text)
            self.assertNotIn("PersistentVolumeClaim", text)
            self.assertNotIn("claimName:", text)
            self.assertNotIn("NODE_PLACEHOLDER", text)
            rejected = subprocess.run(
                ["bash", str(APP / "build-and-push.sh"), "registry.local:5000", str(manifest)],
                env={**os.environ, "PATH": f"{directory}:{os.environ['PATH']}",
                     "KUBERNETES_NODE": "another-node"},
                capture_output=True, text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("target node", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
