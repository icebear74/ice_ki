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
            for command in ("install", "sudo", "curl", "docker", "stat", "findmnt"):
                stub = temporary / command
                script = '#!/bin/sh\nprintf "%s\\n" "$*" >> "$DOCKER_CALLS"\n' if command == "docker" else "#!/bin/sh\nexit 0\n"
                if command == "stat":
                    script = "#!/bin/sh\necho 10001:10001\n"
                if command == "findmnt":
                    script = "#!/bin/sh\necho /mnt/data\n"
                stub.write_text(script, encoding="utf-8")
                stub.chmod(0o755)
            output = temporary / "deploy.yaml"
            docker_calls = temporary / "docker-calls"
            result = subprocess.run(
                ["bash", str(app_dir / "build-and-push.sh"), "registry.local:5000", str(output)],
                env={**os.environ, "PATH": f"{temporary}:{os.environ['PATH']}", "IMAGE_TAG": "test",
                     "DOCKER_CALLS": str(docker_calls)},
                check=True,
                capture_output=True,
                text=True,
            )
            manifest = output.read_text(encoding="utf-8")
            self.assertIn("registry.local:5000/translations:test", manifest)
            self.assertIn("path: /mnt/data/ice-brain/translation", manifest)
            self.assertTrue(manifest.endswith(
                (app_dir / "k8s/prompts-configmap.yaml").read_text(encoding="utf-8")
            ))
            self.assertIn("kind: ConfigMap", manifest)
            self.assertIn("name: translations-prompts", manifest)
            fp16_output = temporary / "deploy-fp16.yaml"
            fp16_manifest = fp16_output.read_text(encoding="utf-8")
            self.assertIn('value: "4bit"', manifest)
            self.assertIn('value: "fp16"', fp16_manifest)
            self.assertEqual(fp16_manifest.replace('value: "fp16"', 'value: "4bit"'), manifest)
            self.assertIn(f"kubectl apply -f {output}", result.stdout)
            self.assertIn(f"kubectl apply -f {fp16_output}", result.stdout)
            self.assertIn("type: Recreate", fp16_manifest)
            q8_output = temporary / "deploy-q8.yaml"
            q8_manifest = q8_output.read_text(encoding="utf-8")
            self.assertEqual(
                q8_manifest.replace("registry.local:5000/translations:test-q8", "registry.local:5000/translations:test")
                .replace('value: "q8"', 'value: "4bit"')
                .replace("unsloth/Hy-MT2-7B-GGUF", "tencent/Hy-MT2-7B"),
                manifest,
            )
            self.assertIn(f"kubectl apply -f {q8_output}", result.stdout)
            calls = docker_calls.read_text(encoding="utf-8")
            self.assertIn(f"build -f {app_dir / 'Dockerfile.q8'} -t 127.0.0.1:5000/translations:test-q8", calls)
            self.assertIn("push 127.0.0.1:5000/translations:test-q8", calls)

    def test_existing_manifests_remain_available_if_q8_build_fails(self):
        app_dir = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            for command in ("install", "sudo", "curl", "docker", "stat", "findmnt"):
                stub = temporary / command
                script = '#!/bin/sh\n[ "$1" != "build" ] || [ "$2" != "-f" ]\n' if command == "docker" else "#!/bin/sh\nexit 0\n"
                if command == "stat":
                    script = "#!/bin/sh\necho 10001:10001\n"
                if command == "findmnt":
                    script = "#!/bin/sh\necho /mnt/data\n"
                stub.write_text(script, encoding="utf-8")
                stub.chmod(0o755)
            output = temporary / "deploy.yaml"
            result = subprocess.run(
                ["bash", str(app_dir / "build-and-push.sh"), "registry.local:5000", str(output)],
                env={**os.environ, "PATH": f"{temporary}:{os.environ['PATH']}"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(output.exists())
            self.assertTrue((temporary / "deploy-fp16.yaml").exists())
            self.assertIn(f"kubectl apply -f {output}", result.stdout)
            self.assertFalse((temporary / "deploy-q8.yaml").exists())


if __name__ == "__main__":
    unittest.main()
