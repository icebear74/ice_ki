import os
from pathlib import Path
import subprocess
import tempfile
import unittest


APP = Path(__file__).resolve().parents[1]


class DeployTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.log = self.directory / "calls"
        self.manifest = self.directory / "applied.yaml"
        stubs = {
            "hostname": 'echo ice-nas',
            "findmnt": 'echo "${TEST_MOUNT:-/mnt/data}"',
            "stat": 'echo 10001:10001',
            "install": ':',
            "curl": ':',
            "docker": '''
printf "docker %s\\n" "$*" >> "$CALLS"
if [ "$1" = build ] && [ "${FAIL_BUILD:-}" = yes ]; then exit 1; fi
if [ "$1" = image ]; then
    echo sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
fi
''',
            "kubectl": '''
printf "kubectl %s\\n" "$*" >> "$CALLS"
if [ "$1" = get ]; then echo node/ice-nas; fi
if [ "$1" = apply ]; then cp "$3" "$APPLIED"; fi
''',
        }
        for name, body in stubs.items():
            path = self.directory / name
            path.write_text(f"#!/bin/sh\nset -e\n{body}\n", encoding="utf-8")
            path.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{self.directory}:{os.environ['PATH']}",
            "CALLS": str(self.log),
            "APPLIED": str(self.manifest),
        }

    def run_deploy(self, *args, **env):
        return subprocess.run(
            ["bash", str(APP / "deploy.sh"), *args],
            env={**self.env, **env},
            text=True,
            capture_output=True,
        )

    def test_build_push_apply_and_wait(self):
        result = self.run_deploy("registry.local:5000", "ice-nas", IMAGE_TAG="test")
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = self.manifest.read_text(encoding="utf-8")
        self.assertIn("image: registry.local:5000/moe-chat:test", manifest)
        self.assertIn("kubernetes.io/hostname: ice-nas", manifest)
        self.assertIn("path: /mnt/data/moe-chat", manifest)
        self.assertIn('            - --ctx-size\n            - "32768"', manifest)
        self.assertIn('            - --reasoning\n            - "on"', manifest)
        self.assertIn("moe-chat/image-id: sha256:", manifest)
        self.assertNotIn("NODE_PLACEHOLDER", manifest)
        calls = self.log.read_text(encoding="utf-8")
        self.assertIn("docker push 127.0.0.1:5000/moe-chat:test", calls)
        self.assertIn("kubectl apply -f ", calls)
        self.assertIn("rollout status deployment/moe-chat --timeout=125m", calls)

    def test_missing_mount_stops_before_build(self):
        result = self.run_deploy("registry.local:5000", "ice-nas", TEST_MOUNT="/")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a mounted filesystem", result.stderr)
        self.assertFalse(self.log.exists())

    def test_wrong_node_stops_before_build(self):
        result = self.run_deploy("registry.local:5000", "other-node")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("target node", result.stderr)
        self.assertFalse(self.log.exists())

    def test_invalid_registry_is_rejected(self):
        result = self.run_deploy("registry.local:5000/unsafe", "ice-nas")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())

    def test_failed_build_does_not_apply(self):
        result = self.run_deploy("registry.local:5000", "ice-nas", FAIL_BUILD="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("kubectl apply", self.log.read_text(encoding="utf-8"))
        self.assertFalse(self.manifest.exists())


if __name__ == "__main__":
    unittest.main()
