import os
from pathlib import Path
import subprocess
import tempfile
import unittest


APP = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.geteuid() == 0, "deployment requires root")
class BrainDeployTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        stubs = {
            "hostname": "echo ice-nas",
            "findmnt": "echo /mnt/data",
            "stat": "echo 10001:10001",
            "install": ":",
            "curl": ":",
            "mariadb": """
case "$*" in
  *'SELECT VERSION()'*) echo "${DB_VERSION:-11.7.2-MariaDB}" ;;
  *'information_schema.SCHEMATA'*) echo "${OCCUPIED:-0}" ;;
  *'SELECT owner_token'*)
    if [ "${UNOWNED:-}" != yes ]; then
      printf 'ice-brain-chat-v1:%s' "$(cat "$TEST_DIR/db-password")" | sha256sum | cut -d ' ' -f1
    fi ;;
  *'SELECT 1'*) echo 1 ;;
  *) cat > /dev/null ;;
esac
""",
            "docker": """
printf 'docker %s\\n' "$*" >> "$CALLS"
if [ "$1" = build ] && [ "${FAIL_BUILD:-}" = yes ]; then exit 1; fi
if [ "$1" = image ]; then
  echo sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
fi
""",
            "kubectl": """
printf 'kubectl %s\\n' "$*" >> "$CALLS"
case "$*" in
  'get nodes '*allocatable*) echo "${GPU_SHARES:-2}" ;;
  'get nodes '*jsonpath*) echo 192.0.2.10 ;;
  'get nodes '*) echo node/ice-nas ;;
  'create namespace '*) echo namespace ;;
  'apply -f -') cat > /dev/null ;;
  *' get deployments -o json')
    if [ "${ACTIVE_DEPLOYMENT:-}" = yes ]; then
      echo '{"items":[{"metadata":{"name":"moe-chat"},"spec":{"replicas":1}}]}'
    elif [ "${ACTIVE_DEPLOYMENT:-}" = menu ]; then
      echo '{"items":[{"metadata":{"name":"menu"},"spec":{"replicas":1}},{"metadata":{"name":"moe-chat"},"spec":{"replicas":0}}]}'
    else
      echo '{"items":[]}'
    fi ;;
  *' get secret ice-brain-credentials --ignore-not-found -o name')
    if [ -f "$TEST_DIR/db-password" ]; then echo secret/ice-brain-credentials; fi ;;
  *' create secret generic ice-brain-credentials '*)
    for arg in "$@"; do
      case "$arg" in
        --from-file=db-password=*) cp "${arg#--from-file=db-password=}" "$TEST_DIR/db-password" ;;
        --from-file=admin-password=*) cp "${arg#--from-file=admin-password=}" "$TEST_DIR/admin-password" ;;
      esac
    done ;;
  *'.data.db-password}'*) base64 -w0 "$TEST_DIR/db-password" ;;
  *'.data.admin-password}'*) base64 -w0 "$TEST_DIR/admin-password" ;;
  'apply -f '*) cp "$3" "$APPLIED" ;;
esac
""",
        }
        for name, body in stubs.items():
            path = self.directory / name
            path.write_text(f"#!/bin/sh\nset -e\n{body}\n", encoding="utf-8")
            path.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{self.directory}:{os.environ['PATH']}",
            "TEST_DIR": str(self.directory),
            "CALLS": str(self.directory / "calls"),
            "APPLIED": str(self.directory / "manifest"),
        }

    def run_deploy(self, **overrides):
        return subprocess.run(
            ["bash", str(APP / "deploy-brain.sh"), "registry.local:5000", "ice-nas"],
            env={**self.env, **overrides}, text=True, capture_output=True,
        )

    def test_deploy_uses_private_model_and_reuses_credentials(self):
        first = self.run_deploy()
        self.assertEqual(first.returncode, 0, first.stderr)
        calls = (self.directory / "calls").read_text()
        self.assertIn(f"docker build -t 127.0.0.1:5000/ice-brain:1.0 {APP}/..", calls)
        db_password = (self.directory / "db-password").read_text()
        admin_password = (self.directory / "admin-password").read_text()
        manifest = (self.directory / "manifest").read_text()
        self.assertIn("            - 127.0.0.1", manifest)
        self.assertIn("targetPort: brain-http", manifest)
        self.assertIn("registry.local:5000/ice-brain:1.0", manifest)
        self.assertIn('name: ICE_CPU_THREADS\n              value: "4"', manifest)
        self.assertIn("name: ICE_BACKGROUND_DEVICE\n              value: cuda:0", manifest)
        self.assertEqual(manifest.count('cpu: "4"'), 2)
        self.assertEqual(manifest.count('nvidia.com/gpu: "1"'), 4)
        self.assertIn('value: "192.0.2.10"', manifest)
        self.assertIn("path: /mnt/data/ice-brain/shared/models/moe", manifest)
        self.assertIn("path: /mnt/data/ice-brain/chat", manifest)
        self.assertNotIn(db_password, manifest)
        self.assertNotIn(admin_password, first.stdout)
        second = self.run_deploy()
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual((self.directory / "db-password").read_text(), db_password)
        self.assertEqual((self.directory / "admin-password").read_text(), admin_password)

    def test_rejects_existing_unowned_database(self):
        result = self.run_deploy(OCCUPIED="1", UNOWNED="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to change", result.stderr)
        self.assertFalse((self.directory / "manifest").exists())

    def test_existing_owned_database_can_be_reused(self):
        (self.directory / "db-password").write_text("a" * 64)
        (self.directory / "admin-password").write_text("b" * 48)
        result = self.run_deploy(OCCUPIED="2")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_existing_secret_does_not_authorize_an_unowned_database(self):
        (self.directory / "db-password").write_text("a" * 64)
        (self.directory / "admin-password").write_text("b" * 48)
        result = self.run_deploy(OCCUPIED="1", UNOWNED="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to change", result.stderr)
        self.assertFalse((self.directory / "manifest").exists())

    def test_rejects_old_database_version(self):
        result = self.run_deploy(DB_VERSION="11.6.2-MariaDB")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("11.7 or newer", result.stderr)

    def test_requires_two_time_sliced_gpu_shares(self):
        result = self.run_deploy(GPU_SHARES="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("at least two nvidia.com/gpu shares", result.stderr)
        self.assertFalse((self.directory / "manifest").exists())

    def test_build_failure_does_not_apply_deployment(self):
        result = self.run_deploy(FAIL_BUILD="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.directory / "manifest").exists())

    def test_common_setup_stages_internal_chat_without_starting_gpu(self):
        result = self.run_deploy(STAGE_ONLY="1", ICE_NAMESPACE="ice-brain")
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = (self.directory / "manifest").read_text()
        self.assertIn("namespace: ice-brain", manifest)
        self.assertIn("replicas: 0", manifest)
        self.assertIn("type: ClusterIP", manifest)
        self.assertNotIn("nodePort:", manifest)
        self.assertIn("value: ice_brain_chat_v1", manifest)
        self.assertNotIn("rollout status", (self.directory / "calls").read_text())

    def test_staging_cannot_stop_an_active_chat(self):
        result = self.run_deploy(STAGE_ONLY="1", ACTIVE_DEPLOYMENT="yes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to stage", result.stderr)
        self.assertFalse((self.directory / "manifest").exists())

    def test_running_menu_does_not_block_chat_staging(self):
        result = self.run_deploy(STAGE_ONLY="1", ACTIVE_DEPLOYMENT="menu")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(" scale ", (self.directory / "calls").read_text())


if __name__ == "__main__":
    unittest.main()
