"""Keep a readiness marker only after the translation model is installed."""
from __future__ import annotations

import json
import os
import signal
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
CATALOG = Path(__file__).with_name("models.json")
READY = Path("/tmp/ollama-model-ready")


def main() -> None:
    READY.unlink(missing_ok=True)
    model = json.loads(CATALOG.read_text(encoding="utf-8"))["ollama_model"]
    deadline = time.monotonic() + 300
    while True:
        try:
            with urllib.request.urlopen(f"{URL}/api/tags", timeout=5) as response:
                names = [entry["name"] for entry in json.load(response)["models"]]
            break
        except (OSError, ValueError, KeyError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError("Ollama wurde nicht bereit.") from exc
            time.sleep(3)
    if model not in names:
        if os.environ.get("COMFYUI_REQUIRE_PRELOADED") == "1":
            raise RuntimeError(f"{model} fehlt: zuerst im Ice-Brain-Menue vorladen.")
        print(f"Lade Ollama-Modell {model} ...", flush=True)
        request = urllib.request.Request(
            f"{URL}/api/pull",
            data=json.dumps({"name": model, "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=3600) as response:
            result = json.load(response)
        if result.get("status") != "success":
            raise RuntimeError(f"Ollama-Modell konnte nicht geladen werden: {result}")
    READY.touch()
    print(f"Ollama-Modell {model} ist bereit.", flush=True)
    signal.pause()


if __name__ == "__main__":
    main()
