import base64
import os
import pathlib
import subprocess
import tempfile
import unittest


REPOSITORY = pathlib.Path(__file__).resolve().parents[3]
DEPLOY_SCRIPT = REPOSITORY / "ice_brain" / "deploy.sh"
MENU_TEMPLATE = REPOSITORY / "ice_brain" / "deploy" / "menu.yaml"


FAKE_COMMAND = r'''#!/usr/bin/env python3
import base64
import json
import os
import pathlib
import secrets
import sys

command = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
state = pathlib.Path(os.environ["MOCK_STATE"])
events = pathlib.Path(os.environ["MOCK_EVENTS"])

def event(value):
    with events.open("a") as stream:
        stream.write(value + "\n")

if command == "kubectl":
    if "scale" in args:
        event("scale " + " ".join(args))
        if os.environ.get("MOCK_ACTIVE_SERVICES") == "1":
            sys.exit("refused to scale an active service")
    if args[:2] == ["create", "namespace"]:
        print("apiVersion: v1\nkind: Namespace")
    elif args[:2] == ["apply", "-f"]:
        if args[2] == "-":
            sys.stdin.read()
            event("namespace-apply")
        else:
            manifest = pathlib.Path(args[2]).read_text()
            if "kind: ServiceAccount" in manifest:
                if "MENU_IMAGE_ID_PLACEHOLDER" in manifest or "ice-brain/image-id: sha256:" not in manifest:
                    raise SystemExit("menu image rollout annotation was not rendered")
                event("menu-apply")
            else:
                event("other-apply")
    elif "rollout" in args:
        event("menu-rollout")
    elif "create" in args and "secret" in args:
        for arg in args:
            if arg.startswith("--from-file="):
                key, path = arg[len("--from-file="):].split("=", 1)
                (state / key).write_bytes(pathlib.Path(path).read_bytes())
        (state / "shared-created").touch()
        event("secret-create")
    elif "get" in args and "secret" in args:
        name = args[args.index("secret") + 1]
        if (os.environ.get("MOCK_CHAT_ONLY") == "1"
                and name == "ice-menu-credentials"
                and not (state / "shared-created").exists()
                and "--ignore-not-found" in args):
            raise SystemExit(0)
        if "db-password" not in (state / "db-password").name or not (state / "db-password").exists():
            if "--ignore-not-found" in args:
                raise SystemExit(0)
        if "-o" in args:
            output = args[args.index("-o") + 1]
            if output == "name":
                print("secret/" + name)
            elif "db-password" in output:
                print(base64.b64encode((state / "db-password").read_bytes()).decode(), end="")
            elif "admin-password" in output:
                print(base64.b64encode((state / "admin-password").read_bytes()).decode(), end="")
    elif "get" in args and "nodes" in args:
        output = args[args.index("-o") + 1]
        print("node/testnode" if output == "name" else "192.0.2.10")
    elif "get" in args and "services" in args:
        if os.environ.get("MOCK_NODEPORT_COLLISION") == "1":
            print('{"items":[{"metadata":{"name":"other","namespace":"other"},"spec":{"ports":[{"nodePort":30864}]}}]}')
        else:
            print('{"items":[]}')
    else:
        event("kubectl " + " ".join(args))
elif command in ("mariadb", "mysql"):
    if "--defaults-extra-file=" in " ".join(args):
        event("db-account-verified")
    elif "-Nse" in args:
        query = args[args.index("-Nse") + 1]
        if "VERSION()" in query:
            print("11.7.2-MariaDB")
        elif "information_schema.SCHEMATA" in query:
            print(os.environ.get("MOCK_DB_COLLISION", "0"))
        elif "information_schema.TABLES" in query:
            print("0")
        else:
            event("db-query")
    else:
        sys.stdin.read()
        event("db-provision")
elif command == "docker":
    if args[:1] == ["build"]:
        image = args[args.index("-t") + 1]
        event("docker-build " + image)
        if image.endswith("/ice-brain-menu:test") and os.environ.get("MOCK_MENU_BUILD_FAIL") == "1":
            raise SystemExit(1)
    elif args[:2] == ["image", "inspect"]:
        print("sha256:" + "a" * 64)
        event("docker-inspect")
    elif args[:1] == ["push"]:
        event("docker-push " + args[1])
elif command == "openssl":
    if args[:2] == ["rand", "-hex"]:
        print(secrets.token_hex(int(args[2])))
elif command == "curl":
    pass
elif command == "findmnt":
    print("/mnt/data")
elif command == "hostname":
    print("testnode")
elif command == "stat":
    print("10001:10001" if args[1] == "%u:%g" else "770")
elif command == "install":
    pass
elif command == "readlink":
    print("/resolved-through-symlink" if os.environ.get("MOCK_SYMLINK") == "1" else args[-1])
else:
    event(command + " " + " ".join(args))
'''


class SetupDeploymentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix=".ice-menu-setup-test-", dir=REPOSITORY
        )
        self.addCleanup(self.temporary.cleanup)
        self.root = pathlib.Path(self.temporary.name)
        self.brain_dir = self.root / "ice_brain"
        self.deploy_dir = self.brain_dir / "deploy"
        self.deploy_dir.mkdir(parents=True)
        (self.brain_dir / "menu").mkdir()
        (self.brain_dir / "menu" / "keyfile.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "with Path(os.environ['MOCK_EVENTS']).open('a') as f: f.write('key-checked\\n')\n"
        )
        (self.brain_dir / "moe_chat").mkdir()
        (self.brain_dir / "comfyui_webui").mkdir()
        (self.brain_dir / "deploy.sh").write_bytes(DEPLOY_SCRIPT.read_bytes())
        (self.brain_dir / "deploy.sh").chmod(0o755)
        (self.deploy_dir / "menu.yaml").write_bytes(MENU_TEMPLATE.read_bytes())
        for module, script in (
            ("chat", "moe_chat/deploy-brain.sh"),
            ("images", "comfyui_webui/deploy.sh"),
        ):
            child_path = self.brain_dir / script
            child_path.parent.mkdir(parents=True, exist_ok=True)
            child_path.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"printf 'child:{module} stage=%s namespace=%s args=%s,%s\\n' "
                '"$STAGE_ONLY" "$ICE_NAMESPACE" "$1" "$2" >> "$MOCK_EVENTS"\n'
            )
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.state = self.root / "state"
        self.state.mkdir()
        self.events = self.root / "events"
        for name in (
            "kubectl", "mariadb", "docker", "openssl", "curl", "findmnt",
            "hostname", "stat", "install", "readlink",
        ):
            executable = self.bin_dir / name
            executable.write_text(FAKE_COMMAND)
            executable.chmod(0o755)
        self.environment = os.environ.copy()
        self.environment.update(
            {
                "PATH": f"{self.bin_dir}:{os.environ['PATH']}",
                "MOCK_STATE": str(self.state),
                "MOCK_EVENTS": str(self.events),
                "MOCK_ACTIVE_SERVICES": "1",
                "PUSH_REGISTRY": "push.local:5000",
                "IMAGE_TAG": "test",
            }
        )

    def run_setup(self, registry="pull.local:5000", **environment):
        env = self.environment.copy()
        env.update(environment)
        return subprocess.run(
            ["bash", str(self.brain_dir / "deploy.sh"), registry, "testnode"],
            cwd=self.root,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def event_log(self):
        return self.events.read_text().splitlines() if self.events.exists() else []

    def test_stages_modules_before_applying_menu_without_scaling_active_workloads(self):
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stderr)
        events = self.event_log()
        chat = events.index(
            "child:chat stage=1 namespace=ice-brain args=pull.local:5000,testnode"
        )
        images = events.index(
            "child:images stage=1 namespace=ice-brain args=pull.local:5000,testnode"
        )
        menu_build = events.index("docker-build push.local:5000/ice-brain-menu:test")
        menu_apply = events.index("menu-apply")
        self.assertLess(chat, images)
        self.assertLess(images, menu_build)
        self.assertLess(menu_build, menu_apply)
        self.assertIn("menu-rollout", events)
        self.assertFalse(any(line.startswith("scale ") for line in events))

    def test_reuses_secret_credentials_on_repeat_run(self):
        first = self.run_setup()
        self.assertEqual(first.returncode, 0, first.stderr)
        credentials = {
            key: (self.state / key).read_bytes()
            for key in ("db-password", "admin-password")
        }
        second = self.run_setup()
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(
            credentials,
            {key: (self.state / key).read_bytes() for key in credentials},
        )
        self.assertEqual(self.event_log().count("secret-create"), 1)
        combined_output = first.stdout + first.stderr + second.stdout + second.stderr
        for value in credentials.values():
            self.assertNotIn(value.decode(), combined_output)
        self.assertEqual(list(self.brain_dir.glob(".setup.*")), [])

    def test_reuses_existing_menu_credentials_without_replacing_them(self):
        (self.state / "db-password").write_text("a" * 64)
        (self.state / "admin-password").write_text("b" * 48)
        result = self.run_setup(MOCK_DB_COLLISION="2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.state / "db-password").read_text(), "a" * 64)
        self.assertIn("db-account-verified", self.event_log())
        self.assertNotIn("secret-create", self.event_log())

    def test_does_not_adopt_chat_credentials_for_menu_database(self):
        (self.state / "db-password").write_text("a" * 64)
        (self.state / "admin-password").write_text("b" * 48)
        result = self.run_setup(MOCK_CHAT_ONLY="1", MOCK_DB_COLLISION="2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing to change", result.stderr)
        self.assertNotIn("secret-create", self.event_log())

    def test_aborts_on_database_or_user_collision_without_secret(self):
        result = self.run_setup(MOCK_DB_COLLISION="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists without the Kubernetes Secret", result.stderr)
        self.assertFalse(any(line.startswith("child:") for line in self.event_log()))
        self.assertFalse((self.state / "db-password").exists())

    def test_rejects_bad_registry_before_setup(self):
        result = self.run_setup(registry="bad registry")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid registry", result.stderr)
        self.assertEqual(self.event_log(), [])

    def test_nodeport_collision_stops_before_provisioning_database(self):
        result = self.run_setup(MOCK_NODEPORT_COLLISION="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("NodePort 30864 is already in use", result.stderr)
        self.assertNotIn("secret-create", self.event_log())
        self.assertFalse(any(line.startswith("child:") for line in self.event_log()))

    def test_rejects_symlinked_data_path(self):
        result = self.run_setup(MOCK_SYMLINK="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must not be a symbolic link", result.stderr)
        self.assertFalse(any(line.startswith("child:") for line in self.event_log()))

    def test_menu_build_failure_does_not_apply_menu_manifest(self):
        result = self.run_setup(MOCK_MENU_BUILD_FAIL="1")
        self.assertNotEqual(result.returncode, 0)
        events = self.event_log()
        self.assertIn(
            "child:chat stage=1 namespace=ice-brain args=pull.local:5000,testnode",
            events,
        )
        self.assertIn(
            "child:images stage=1 namespace=ice-brain args=pull.local:5000,testnode",
            events,
        )
        self.assertNotIn("menu-apply", events)
        self.assertNotIn("menu-rollout", events)


if __name__ == "__main__":
    unittest.main()
