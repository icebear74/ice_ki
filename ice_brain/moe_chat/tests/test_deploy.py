import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch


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
        self.assertIn("path: /mnt/data/ice-brain/shared/models/moe", manifest)
        self.assertIn('            - --ctx-size\n            - "32768"', manifest)
        self.assertIn('            - --reasoning\n            - "on"', manifest)
        self.assertIn('            - --ui-config-file\n            - /config/ui-config.json', manifest)
        self.assertIn("            name: moe-chat-ui-config", manifest)
        config_document = next(
            doc for doc in manifest.split("\n---\n")
            if "\nkind: ConfigMap\n" in doc
        )
        ui_config = json.loads(config_document.split("  ui-config.json: |\n", 1)[1])
        self.assertIn("systemMessage", ui_config)
        self.assertIn("Deutsch", ui_config["systemMessage"])
        self.assertIn("Denktext angezeigt wird", ui_config["systemMessage"])
        checksum = hashlib.sha256((APP / "k8s/deploy.yaml").read_bytes()).hexdigest()
        self.assertIn(f"moe-chat/config-checksum: {checksum}", manifest)
        self.assertIn("moe-chat/image-id: sha256:", manifest)
        self.assertNotIn("NODE_PLACEHOLDER", manifest)
        self.assertNotIn("CONFIG_CHECKSUM_PLACEHOLDER", manifest)
        calls = self.log.read_text(encoding="utf-8")
        self.assertIn("docker push 127.0.0.1:5000/moe-chat:test", calls)
        self.assertIn("kubectl apply -f ", calls)
        self.assertIn("rollout status deployment/moe-chat --timeout=125m", calls)

    def test_config_change_updates_rollout_checksum(self):
        project = self.directory / "project"
        shutil.copytree(APP, project)
        with patch(f"{__name__}.APP", project):
            first = self.run_deploy("registry.local:5000", "ice-nas")
            self.assertEqual(first.returncode, 0, first.stderr)
            first_manifest = self.manifest.read_text(encoding="utf-8")
            template = project / "k8s/deploy.yaml"
            template.write_text(
                template.read_text(encoding="utf-8").replace("Antworte präzise.", "Antworte klar."),
                encoding="utf-8",
            )
            second = self.run_deploy("registry.local:5000", "ice-nas")
            self.assertEqual(second.returncode, 0, second.stderr)
            second_manifest = self.manifest.read_text(encoding="utf-8")

        def checksum(manifest):
            return next(line for line in manifest.splitlines() if "moe-chat/config-checksum:" in line)

        self.assertNotEqual(checksum(first_manifest), checksum(second_manifest))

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
