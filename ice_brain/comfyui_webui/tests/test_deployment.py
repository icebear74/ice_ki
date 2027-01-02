from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import struct
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import main
from deploy import download_models, ollama_model, smoke_test


class DownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = b"checkpoint test content"
        self.model = {
            "filename": "model.safetensors",
            "url": "https://huggingface.co/example/model/resolve/main/model.safetensors",
            "sha256": hashlib.sha256(self.payload).hexdigest(),
        }

    def test_download_is_checked_and_token_not_forwarded_on_redirect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with patch.object(download_models.urllib.request, "urlopen", return_value=io.BytesIO(self.payload)) as open_mock:
                download_models.download(self.model, directory, "token-value")
            self.assertEqual((directory / self.model["filename"]).read_bytes(), self.payload)
            self.assertEqual(len(list(directory.iterdir())), 1)
            original_request = open_mock.call_args.args[0]
            self.assertEqual(original_request.get_header("Authorization"), "Bearer token-value")
            redirected = urllib.request.HTTPRedirectHandler().redirect_request(
                original_request, None, 302, "Found", {}, "https://cdn.example/model"
            )
            self.assertIsNone(redirected.get_header("Authorization"))

    def test_existing_mismatch_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / self.model["filename"]
            path.write_bytes(b"existing")
            with patch.object(download_models.urllib.request, "urlopen") as open_mock:
                with self.assertRaisesRegex(RuntimeError, "nicht ueberschrieben"):
                    download_models.download(self.model, path.parent)
            open_mock.assert_not_called()
            self.assertEqual(path.read_bytes(), b"existing")

    def test_invalid_download_leaves_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with patch.object(download_models.urllib.request, "urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaisesRegex(RuntimeError, "Pruefsumme"):
                    download_models.download(self.model, directory)
            self.assertEqual(list(directory.iterdir()), [])

    def test_required_preloading_does_not_download_missing_checkpoint_at_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            catalog = directory / "models.json"
            catalog.write_text(json.dumps({"checkpoints": [self.model]}))
            with (
                patch.dict(os.environ, {"COMFYUI_REQUIRE_PRELOADED": "1"}),
                patch.object(download_models, "CHECKPOINTS", directory / "checkpoints"),
                patch.object(download_models, "CATALOG", catalog),
                patch.object(download_models, "download") as download,
            ):
                with self.assertRaisesRegex(RuntimeError, "Menue vorladen"):
                    download_models.main()
                download.assert_not_called()

    def test_required_preloading_does_not_pull_ollama_model_at_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.dict(os.environ, {"COMFYUI_REQUIRE_PRELOADED": "1"}),
                patch.object(ollama_model, "READY", Path(tmp) / "ready"),
                patch.object(ollama_model.urllib.request, "urlopen",
                             return_value=io.BytesIO(b'{"models":[]}')) as opened,
            ):
                with self.assertRaisesRegex(RuntimeError, "Menue vorladen"):
                    ollama_model.main()
                self.assertEqual(opened.call_count, 1)


class DeploymentPresetTests(unittest.TestCase):
    def test_presets_are_seeded_once_without_overwriting_existing_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "mappings.json"
            with (
                patch.dict(os.environ, {"COMFYUI_DEPLOY_PRESETS": "1"}),
                patch.object(main._mappings, "DATA_DIR", directory),
                patch.object(main._mappings, "MAPPINGS_FILE", path),
            ):
                main._seed_deployment_mappings()
                seeded = json.loads(path.read_text())
                catalog = json.loads((main.APP_DIR / "deploy" / "models.json").read_text())
                self.assertEqual([m["checkpoint"] for m in seeded], [m["filename"] for m in catalog["checkpoints"]])
                self.assertTrue(all(m["ollama_model"] == catalog["ollama_model"] for m in seeded))
                main._seed_deployment_mappings()
                self.assertEqual(json.loads(path.read_text()), seeded)
                path.write_text('[{"name":"existing","display_name":"Keep my preset"}]')
                main._seed_deployment_mappings()
                persisted = json.loads(path.read_text())
                self.assertEqual(persisted[0], {"name": "existing", "display_name": "Keep my preset"})
                self.assertEqual(len(persisted), len(catalog["checkpoints"]) + 1)


class OllamaSetupTests(unittest.TestCase):
    def test_existing_model_is_not_pulled_again(self) -> None:
        catalog = json.loads(ollama_model.CATALOG.read_text())
        tags = json.dumps({"models": [{"name": catalog["ollama_model"]}]}).encode()
        with tempfile.TemporaryDirectory() as tmp:
            ready = Path(tmp) / "ready"
            with (
                patch.object(ollama_model, "READY", ready),
                patch.object(ollama_model.urllib.request, "urlopen", return_value=io.BytesIO(tags)) as open_mock,
                patch.object(ollama_model.signal, "pause"),
            ):
                ollama_model.main()
            self.assertTrue(ready.exists())
            self.assertEqual(open_mock.call_count, 1)


class SmokeTestTests(unittest.TestCase):
    def test_checkpoint_test_retrieves_expected_png(self) -> None:
        template = json.loads((main.APP_DIR / "workflow_template.json").read_text())
        history = {"id-1": {"outputs": {"7": {"images": [{"filename": "test.png", "type": "output"}]}}}}
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + struct.pack(">II", 1024, 1024)
        with (
            patch.object(smoke_test, "json_request", side_effect=[{"prompt_id": "id-1"}, history]) as json_mock,
            patch.object(smoke_test, "request", return_value=png),
        ):
            smoke_test.test_checkpoint("model.safetensors", template)
        submitted = json_mock.call_args_list[0].args[1]["prompt"]
        self.assertEqual(submitted["1"]["inputs"]["ckpt_name"], "model.safetensors")
        self.assertEqual(submitted["4"]["inputs"]["width"], 1024)
        self.assertEqual(template["1"]["inputs"]["ckpt_name"], "")

    def test_smoke_test_calls_services_and_generates_for_both_models(self) -> None:
        catalog = json.loads((main.APP_DIR / "deploy" / "models.json").read_text())
        models = [model["filename"] for model in catalog["checkpoints"]]
        submitted: list[str] = []
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + struct.pack(">II", 1024, 1024)

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def reply(self, body: bytes) -> None:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/":
                    self.reply(b"<html>WebUI</html>")
                elif self.path.startswith("/object_info/"):
                    self.reply(json.dumps({"CheckpointLoaderSimple": {"input": {"required": {
                        "ckpt_name": [models],
                    }}}}).encode())
                elif self.path.startswith("/history/"):
                    self.reply(json.dumps({"id": {"outputs": {"7": {"images": [
                        {"filename": "test.png", "type": "output"},
                    ]}}}}).encode())
                elif self.path.startswith("/view?"):
                    self.reply(png)
                else:
                    self.send_error(404)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/chat":
                    if body["options"]["num_gpu"] != 0 or body["options"]["num_thread"] != 14:
                        self.send_error(400)
                        return
                    self.reply(b'{"message":{"content":"A red apple"}}')
                elif self.path == "/prompt":
                    submitted.append(body["prompt"]["1"]["inputs"]["ckpt_name"])
                    self.reply(b'{"prompt_id":"id"}')
                else:
                    self.send_error(404)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            address = f"http://127.0.0.1:{server.server_port}"
            with (
                patch.object(smoke_test, "WEBUI", address),
                patch.object(smoke_test, "OLLAMA", address),
                patch.object(smoke_test, "COMFY", address),
            ):
                smoke_test.main()
            self.assertEqual(submitted, models)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
