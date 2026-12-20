import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class BuildScriptTests(unittest.TestCase):
    def test_generated_manifest_includes_initial_prompts(self):
        app_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            for command in ("install", "sudo", "curl", "docker"):
                stub = temporary / command
                stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                stub.chmod(0o755)
            output = temporary / "deploy.yaml"
            subprocess.run(
                ["bash", str(app_dir / "build-and-push.sh"), "registry.local:5000", str(output)],
                env={**os.environ, "PATH": f"{temporary}:{os.environ['PATH']}", "IMAGE_TAG": "test"},
                check=True,
                capture_output=True,
                text=True,
            )
            manifest = output.read_text(encoding="utf-8")
            self.assertIn("registry.local:5000/translations:test", manifest)
            self.assertTrue(manifest.endswith(
                (app_dir / "k8s/prompts-configmap.yaml").read_text(encoding="utf-8")
            ))
            self.assertIn("kind: ConfigMap", manifest)
            self.assertIn("name: translations-prompts", manifest)


if __name__ == "__main__":
    unittest.main()
