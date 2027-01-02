import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from menu import app as web
from menu.keyfile import ensure_key, read_key
from menu.preloader import Preloader
from menu.settings import Settings


class Response(io.BytesIO):
    def __init__(self, content=b"", length=None):
        super().__init__(content)
        self.headers = {} if length is None else {"Content-Length": str(length)}


class PreloaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        catalogs = self.root / "catalogs"
        catalogs.mkdir()
        self.payload = b"verified model data"
        self.checksum = hashlib.sha256(self.payload).hexdigest()
        (catalogs / "images.json").write_text(json.dumps({
            "ollama_model": "qwen2.5:1.5b",
            "checkpoints": [{"name": "photo", "display_name": "Photo",
                             "filename": "photo.safetensors", "sha256": self.checksum,
                             "url": "https://huggingface.co/test/photo/resolve/revision/photo.safetensors"}],
        }))
        (catalogs / "chat.json").write_text(json.dumps({
            "moe": {"id": "chat-moe", "name": "MoE", "repo": "Qwen/Qwen3-30B-A3B-GGUF",
                    "quantization": "q4_k_m"},
            "snapshots": [{"id": "chat-background", "name": "Background", "repo": "Qwen/Qwen2.5-0.5B-Instruct"}],
        }))
        self.settings = MagicMock()
        self.settings.get_internal.return_value = "configured-token"
        self.manager = Preloader(self.root, catalogs, self.settings)
        self.addCleanup(self.manager.close)

    def run_download(self, model_id):
        self.manager.start(model_id)
        self.manager.futures[model_id].result(timeout=10)
        return next(item for item in self.manager.list() if item["id"] == model_id)

    def test_progress_verified_file_and_reuse_without_second_payload_download(self):
        with patch("urllib.request.urlopen", side_effect=[
            Response(length=len(self.payload)), Response(self.payload),
        ]) as opened:
            state = self.run_download("photo")
        self.assertEqual(state["state"], "ready")
        self.assertEqual(state["completed"], len(self.payload))
        self.assertEqual(state["total"], len(self.payload))
        self.assertEqual((self.root / "shared/models/checkpoints/photo.safetensors").read_bytes(), self.payload)
        self.assertEqual(opened.call_args_list[1].args[0].get_header("Authorization"), "Bearer configured-token")
        with patch("urllib.request.urlopen", side_effect=OSError("offline")) as opened:
            self.assertEqual(self.run_download("photo")["state"], "ready")
            self.assertEqual(opened.call_count, 0)

    def test_bad_checksum_never_becomes_ready_and_does_not_leave_partial_file(self):
        with patch("urllib.request.urlopen", side_effect=[Response(), Response(b"bad")]):
            state = self.run_download("photo")
        self.assertEqual(state["state"], "error")
        self.assertIn("Pruefsumme", state["error"])
        self.assertFalse((self.root / "shared/models/checkpoints/photo.safetensors").exists())
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_existing_bad_file_is_not_overwritten(self):
        path = self.root / "shared/models/checkpoints/photo.safetensors"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"existing")
        with patch("urllib.request.urlopen", return_value=Response()):
            state = self.run_download("photo")
        self.assertEqual(state["state"], "error")
        self.assertEqual(path.read_bytes(), b"existing")

    def test_cancel_is_cooperative_and_duplicate_download_rejected(self):
        started, released = threading.Event(), threading.Event()

        class WaitingResponse(Response):
            def read(self, size=-1):
                started.set()
                if not released.wait(timeout=5):
                    raise OSError("test did not release the response")
                return super().read(size)

        with patch("urllib.request.urlopen", side_effect=[Response(), WaitingResponse(self.payload)]):
            self.manager.start("photo")
            self.assertTrue(started.wait(timeout=5))
            with self.assertRaisesRegex(ValueError, "bereits"):
                self.manager.start("photo")
            self.manager.cancel("photo")
            released.set()
            self.manager.futures["photo"].result(timeout=10)
        self.assertEqual(self.manager.states["photo"]["state"], "cancelled")
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_huggingface_snapshot_is_in_the_runtime_cache_with_main_revision(self):
        revision = "a" * 40
        metadata = {
            "sha": revision,
            "siblings": [{"rfilename": "model.safetensors", "size": len(self.payload),
                          "lfs": {"sha256": self.checksum}}],
        }
        with patch("urllib.request.urlopen", side_effect=[
            Response(json.dumps(metadata).encode()), Response(self.payload),
        ]):
            state = self.run_download("chat-background")
        self.assertEqual(state["state"], "ready")
        cache = self.root / "chat/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
        self.assertEqual((cache / "refs/main").read_text(), revision)
        self.assertEqual((cache / "snapshots" / revision / "model.safetensors").read_bytes(), self.payload)

    def test_moe_download_creates_marker_used_by_the_integrated_launcher(self):
        metadata = {"sha": "a" * 40, "siblings": [{
            "rfilename": "Qwen3-Q4_K_M.gguf", "size": len(self.payload),
            "lfs": {"sha256": self.checksum},
        }]}
        with patch("urllib.request.urlopen", side_effect=[
            Response(json.dumps(metadata).encode()), Response(self.payload),
        ]):
            self.assertEqual(self.run_download("chat-moe")["state"], "ready")
        spec = importlib.util.spec_from_file_location(
            "moe_launcher", Path(__file__).resolve().parents[2] / "moe_chat/start_preloaded.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        directory = self.root / "shared/models/moe"
        self.assertEqual(module.model_path(directory).name, "Qwen3-Q4_K_M.gguf")
        (directory / "Qwen3-Q4_K_M.gguf").unlink()
        with self.assertRaisesRegex(ValueError, "unvollstaendig"):
            module.model_path(directory)

    def test_ollama_download_uses_real_manifest_and_blob_cache_layout(self):
        config = b'{"model_format":"gguf"}'
        config_sha = hashlib.sha256(config).hexdigest()
        manifest = {
            "schemaVersion": 2,
            "config": {"digest": "sha256:" + config_sha, "size": len(config)},
            "layers": [{"digest": "sha256:" + self.checksum, "size": len(self.payload)}],
        }
        with patch("urllib.request.urlopen", side_effect=[
            Response(json.dumps(manifest).encode()), Response(config), Response(self.payload),
        ]) as opened:
            state = self.run_download("image-translator")
        self.assertEqual(state["state"], "ready")
        self.assertIn("application/vnd.docker.distribution.manifest.v2+json",
                      opened.call_args_list[0].args[0].get_header("Accept"))
        self.assertIsNone(opened.call_args_list[0].args[0].get_header("Authorization"))
        cache = self.root / "shared/models/ollama/models"
        self.assertEqual(json.loads((cache / "manifests/registry.ollama.ai/library/qwen2.5/1.5b").read_text()), manifest)
        self.assertEqual((cache / ("blobs/sha256-" + self.checksum)).read_bytes(), self.payload)

    def test_restart_marks_interrupted_work_as_error(self):
        self.manager.states["photo"] = {"state": "downloading", "completed": 10, "total": 20}
        self.manager._save()
        restarted = Preloader(self.root, self.root / "catalogs", self.settings)
        self.addCleanup(restarted.close)
        self.assertEqual(restarted.states["photo"]["state"], "error")

    def test_unknown_source_and_unsafe_metadata_path_rejected(self):
        with self.assertRaises(ValueError):
            self.manager._open("http://127.0.0.1/private")
        metadata = {"sha": "a" * 40, "siblings": [{"rfilename": "../../secret"}]}
        with patch("urllib.request.urlopen", return_value=Response(json.dumps(metadata).encode())):
            self.assertEqual(self.run_download("chat-moe")["state"], "error")


class ConfigurationTests(unittest.TestCase):
    def test_key_is_reused_and_missing_original_key_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "encryption.key"
            ensure_key(path)
            key = read_key(path)
            ensure_key(path)
            self.assertEqual(read_key(path), key)
            self.assertEqual(path.stat().st_mode & 0o777, 0o400)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                ensure_key(path, require_existing=True)
            self.assertFalse(path.exists())

    def test_keys_are_encrypted_in_database_and_only_masked_in_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "encryption.key"
            ensure_key(path)
            connection = MagicMock()
            cursor = connection.return_value.__enter__.return_value.cursor.return_value
            store = Settings(connection, path)
            store.save("huggingface", "private-api-key")
            encrypted = cursor.execute.call_args.args[1][1]
            self.assertNotIn("private-api-key", encrypted)
            cursor.fetchone.return_value = (encrypted,)
            self.assertEqual(store.get_internal("huggingface"), "private-api-key")
            cursor.fetchall.return_value = [("huggingface",)]
            listing = store.list()
            self.assertNotIn("private-api-key", json.dumps(listing))
            self.assertTrue(listing[0]["configured"])
            other = Path(tmp) / "wrong.key"
            ensure_key(other)
            with self.assertRaisesRegex(ValueError, "entschluesselt"):
                Settings(connection, other).get_internal("huggingface")

    def test_non_admin_cannot_access_keys_or_downloads(self):
        client = TestClient(web.app)
        try:
            self.assertEqual(client.get("/api/admin/config").status_code, 401)
            web.app.dependency_overrides[web.current_user] = lambda: {
                "id": 2, "username": "user", "is_admin": False,
            }
            self.assertEqual(client.get("/api/admin/config").status_code, 403)
            self.assertEqual(client.post("/api/admin/downloads/chat-moe").status_code, 403)
        finally:
            web.app.dependency_overrides.clear()


if __name__ == "__main__":
    unittest.main()
