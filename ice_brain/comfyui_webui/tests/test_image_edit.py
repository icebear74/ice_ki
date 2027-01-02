from __future__ import annotations

import asyncio
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

import main as webui_main


def _png(width: int = 1024, height: int = 768) -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", width, height)
        + b"\x08\x02\x00\x00\x00"
    )


class ImageEditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.input_dir = Path(self.tmp.name)
        self.user = {"username": "tester", "role": "user"}
        self.original_override = webui_main.app.dependency_overrides.get(webui_main.require_user)
        webui_main.app.dependency_overrides[webui_main.require_user] = lambda: self.user
        webui_main._pending_generations.clear()
        self.client = TestClient(webui_main.app)

    def tearDown(self) -> None:
        self.client.close()
        if self.original_override is None:
            webui_main.app.dependency_overrides.pop(webui_main.require_user, None)
        else:
            webui_main.app.dependency_overrides[webui_main.require_user] = self.original_override
        webui_main._pending_generations.clear()
        self.tmp.cleanup()

    @staticmethod
    def _comfy_client():
        response = Mock(status_code=200, is_success=True, text="")
        response.raise_for_status = Mock()
        response.json.side_effect = [
            {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["ragnarok.safetensors", "realvis.safetensors"]]}}}},
            {"prompt_id": "edit-prompt-id"},
        ]
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = False
        client.get.return_value = response
        client.post.return_value = response
        return client

    def test_edit_upload_builds_img2img_graph_and_tracks_gallery_payload(self) -> None:
        comfy = self._comfy_client()
        with (
            patch.object(webui_main, "COMFYUI_INPUT_DIR", str(self.input_dir)),
            patch.object(webui_main.httpx, "AsyncClient", return_value=comfy),
            patch.object(
                webui_main,
                "_translate_german_to_english",
                AsyncMock(side_effect=["a red car in a forest", "blurry"]),
            ),
            patch.object(webui_main, "_cleanup_edit_upload_after_job", AsyncMock()),
        ):
            response = self.client.post(
                "/api/edit-image",
                data={
                    "prompt_de": "Aendere das Wetter zu sonnig",
                    "negative_prompt": "unscharf",
                    "checkpoint": "ragnarok.safetensors",
                    "ollama_model": "qwen2.5:1.5b",
                    "steps": "28",
                    "cfg": "5.5",
                    "seed": "123",
                    "sampler": "dpmpp_2m",
                    "scheduler": "karras",
                    "denoise_strength": "0.65",
                },
                files={"image": ("source.png", _png(), "image/png")},
            )

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["prompt_id"], "edit-prompt-id")
        self.assertEqual(body["actual_seed"], 123)
        submitted = comfy.post.await_args.kwargs["json"]["prompt"]
        image_name = submitted["2"]["inputs"]["image"]
        self.assertTrue(image_name.startswith("iceki-edit-"))
        self.assertTrue((self.input_dir / image_name).exists())
        self.assertEqual(submitted["1"]["inputs"]["ckpt_name"], "ragnarok.safetensors")
        self.assertEqual(submitted["3"]["class_type"], "VAEEncode")
        self.assertEqual(submitted["3"]["inputs"]["pixels"], ["2", 0])
        self.assertEqual(submitted["4"]["inputs"]["text"], "a red car in a forest")
        self.assertEqual(submitted["5"]["inputs"]["text"], "blurry")
        self.assertEqual(submitted["6"]["inputs"]["denoise"], 0.65)
        self.assertEqual(submitted["6"]["inputs"]["seed"], 123)
        tracked = webui_main._pending_generations["edit-prompt-id"]
        self.assertEqual(tracked["username"], "tester")
        self.assertEqual(tracked["payload"].denoise_strength, 0.65)

    def test_rejects_non_png_and_bad_dimensions(self) -> None:
        with patch.object(webui_main, "COMFYUI_INPUT_DIR", str(self.input_dir)):
            invalid_type = self.client.post(
                "/api/edit-image",
                data={"prompt_de": "prompt", "checkpoint": "ragnarok.safetensors", "ollama_model": "qwen"},
                files={"image": ("source.jpg", b"not png", "image/jpeg")},
            )
            invalid_dimensions = self.client.post(
                "/api/edit-image",
                data={"prompt_de": "prompt", "checkpoint": "ragnarok.safetensors", "ollama_model": "qwen"},
                files={"image": ("source.png", _png(1025, 768), "image/png")},
            )
        self.assertEqual(invalid_type.status_code, 415)
        self.assertEqual(invalid_dimensions.status_code, 400)
        self.assertEqual(list(self.input_dir.iterdir()), [])

    def test_requires_shared_input_volume(self) -> None:
        with patch.object(webui_main, "COMFYUI_INPUT_DIR", ""):
            response = self.client.post(
                "/api/edit-image",
                data={"prompt_de": "prompt", "checkpoint": "ragnarok.safetensors", "ollama_model": "qwen"},
                files={"image": ("source.png", _png(), "image/png")},
            )
        self.assertEqual(response.status_code, 503)

    def test_rejects_unavailable_checkpoint_without_writing_upload(self) -> None:
        comfy = self._comfy_client()
        with (
            patch.object(webui_main, "COMFYUI_INPUT_DIR", str(self.input_dir)),
            patch.object(webui_main.httpx, "AsyncClient", return_value=comfy),
        ):
            response = self.client.post(
                "/api/edit-image",
                data={"prompt_de": "prompt", "checkpoint": "missing.safetensors", "ollama_model": "qwen"},
                files={"image": ("source.png", _png(), "image/png")},
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(list(self.input_dir.iterdir()), [])

    def test_completed_job_removes_the_uploaded_source_image(self) -> None:
        image_name = "iceki-edit-" + "a" * 32 + ".png"
        image_path = self.input_dir / image_name
        image_path.write_bytes(_png())
        response = Mock()
        response.raise_for_status = Mock()
        response.json.return_value = {"edit-prompt-id": {"outputs": {}}}
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = False
        client.get.return_value = response
        with (
            patch.object(webui_main, "COMFYUI_INPUT_DIR", str(self.input_dir)),
            patch.object(webui_main.httpx, "AsyncClient", return_value=client),
        ):
            asyncio.run(webui_main._cleanup_edit_upload_after_job("edit-prompt-id", image_name))
        self.assertFalse(image_path.exists())

    def test_workflow_refuses_untrusted_path_and_unet_model(self) -> None:
        kwargs = {
            "checkpoint": "ragnarok.safetensors",
            "translated_prompt": "edit",
            "translated_negative_prompt": "",
            "seed": 1,
            "steps": 30,
            "cfg": 5,
            "sampler": "dpmpp_2m",
            "scheduler": "karras",
            "denoise_strength": 0.5,
        }
        with self.assertRaises(ValueError):
            webui_main._build_img2img_workflow(image_name="../image.png", **kwargs)
        with self.assertRaisesRegex(ValueError, "SDXL-Checkpoint"):
            webui_main._build_img2img_workflow(
                image_name="iceki-edit-" + "a" * 32 + ".png",
                **{**kwargs, "checkpoint": "[unet] model.safetensors"},
            )


if __name__ == "__main__":
    unittest.main()
