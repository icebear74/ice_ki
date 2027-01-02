"""Exercise the translation service and both checkpoints on the GPU."""
from __future__ import annotations

import copy
import json
import os
import struct
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

APP = Path(__file__).resolve().parent.parent
COMFY = os.environ.get("COMFYUI_BASE_URL", "http://comfyui:8188").rstrip("/")
OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")
WEBUI = "http://127.0.0.1:8080"
TIMEOUT = int(os.environ.get("SMOKE_TIMEOUT_SECONDS", "1800"))


def request(url: str, data: dict[str, Any] | None = None, timeout: int = 30) -> bytes:
    payload = None if data is None else json.dumps(data).encode()
    headers = {} if payload is None else {"Content-Type": "application/json"}
    with urllib.request.urlopen(urllib.request.Request(url, data=payload, headers=headers), timeout=timeout) as response:
        return response.read()


def json_request(url: str, data: dict[str, Any] | None = None, timeout: int = 30) -> Any:
    return json.loads(request(url, data, timeout))


def test_checkpoint(model: str, template: dict[str, Any]) -> None:
    workflow = copy.deepcopy(template)
    workflow["1"]["inputs"]["ckpt_name"] = model
    workflow["2"]["inputs"]["text"] = "a small red apple on a wooden table"
    workflow["3"]["inputs"]["text"] = "blurry"
    workflow["4"]["inputs"].update(width=1024, height=1024, batch_size=1)
    workflow["5"]["inputs"].update(
        seed=123, steps=2, cfg=5.0, sampler_name="dpmpp_2m", scheduler="karras"
    )
    workflow["7"]["inputs"]["filename_prefix"] = "deployment_smoke"
    response = json_request(f"{COMFY}/prompt", {"prompt": workflow, "client_id": str(uuid.uuid4())})
    prompt_id = response["prompt_id"]
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        history = json_request(f"{COMFY}/history/{urllib.parse.quote(prompt_id, safe='')}")
        result = history.get(prompt_id)
        if result:
            status = result.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI meldet einen Fehler fuer {model}: {status.get('messages')}")
            images = [image for output in result.get("outputs", {}).values() for image in output.get("images", [])]
            if images:
                image = images[0]
                query = urllib.parse.urlencode({key: image.get(key, "") for key in ("filename", "subfolder", "type")})
                content = request(f"{COMFY}/view?{query}")
                if len(content) < 24 or content[:8] != b"\x89PNG\r\n\x1a\n":
                    raise RuntimeError(f"ComfyUI lieferte kein PNG fuer {model}.")
                if struct.unpack(">II", content[16:24]) != (1024, 1024):
                    raise RuntimeError(f"Das Testbild fuer {model} hat unerwartete Abmessungen.")
                print(f"GPU-Testbild erfolgreich: {model}", flush=True)
                return
        time.sleep(3)
    raise TimeoutError(f"Zeitlimit fuer GPU-Testbild ueberschritten: {model}")


def main() -> None:
    catalog = json.loads((APP / "deploy" / "models.json").read_text(encoding="utf-8"))
    if b"html" not in request(f"{WEBUI}/").lower():
        raise RuntimeError("Die Weboberflaeche liefert keine HTML-Seite.")
    translation = json_request(
        f"{OLLAMA}/api/chat",
        {
            "model": catalog["ollama_model"],
            "messages": [{"role": "user", "content": "Translate into English: Ein roter Apfel"}],
            "stream": False,
            "options": {"num_gpu": 0, "num_thread": 14},
        },
        timeout=180,
    )
    if not translation.get("message", {}).get("content", "").strip():
        raise RuntimeError("Ollama lieferte keine Uebersetzung.")
    print("Weboberflaeche und CPU-Uebersetzung erreichbar.", flush=True)
    info = json_request(f"{COMFY}/object_info/CheckpointLoaderSimple")
    available = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
    template = json.loads((APP / "workflow_template.json").read_text(encoding="utf-8"))
    for model in catalog["checkpoints"]:
        if model["filename"] not in available:
            raise RuntimeError(f"Checkpoint fehlt in ComfyUI: {model['filename']}")
        test_checkpoint(model["filename"], template)


if __name__ == "__main__":
    main()
