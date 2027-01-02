"""Download pinned checkpoints without replacing existing files."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

CATALOG = Path(__file__).with_name("models.json")
CHECKPOINTS = Path(os.environ.get("CHECKPOINT_DIR", "/models/checkpoints"))


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download(model: dict[str, str], directory: Path, token: str = "") -> None:
    name = model["filename"]
    if Path(name).name != name or not model["url"].startswith("https://huggingface.co/"):
        raise ValueError(f"Ungueltige Modellquelle: {name}")
    target = directory / name
    expected = model["sha256"]
    if target.exists():
        if digest(target) != expected:
            raise RuntimeError(f"{target} hat eine falsche Pruefsumme und wird nicht ueberschrieben.")
        print(f"Bereits vorhanden und geprueft: {name}", flush=True)
        return

    request = urllib.request.Request(model["url"], headers={"User-Agent": "comfyui-webui-model-setup"})
    if token:
        # Credentials must not be forwarded to the redirected CDN host.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{name}.", suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            hasher = hashlib.sha256()
            print(f"Lade {name} herunter ...", flush=True)
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(chunk)
                        hasher.update(chunk)
            except urllib.error.HTTPError as exc:
                raise RuntimeError(
                    f"Download von {name} fehlgeschlagen (HTTP {exc.code}). "
                    "Bei Zugriffsbeschraenkungen Hugging-Face-Zugang und HF_TOKEN pruefen."
                ) from exc
        if hasher.hexdigest() != expected:
            raise RuntimeError(f"Pruefsumme von {name} stimmt nicht; Download verworfen.")
        try:
            os.link(temporary, target)
        except FileExistsError:
            if digest(target) != expected:
                raise RuntimeError(f"{target} wurde zwischenzeitlich angelegt und hat eine falsche Pruefsumme.")
        print(f"Download geprueft: {name}", flush=True)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    token = (os.environ.get("HF_TOKEN_SECRET") or os.environ.get("HF_TOKEN", "")).strip()
    for model in catalog["checkpoints"]:
        if os.environ.get("COMFYUI_REQUIRE_PRELOADED") == "1" and not (CHECKPOINTS / model["filename"]).is_file():
            raise RuntimeError(f"{model['filename']} fehlt: zuerst im Ice-Brain-Menue vorladen.")
        download(model, CHECKPOINTS, token)


if __name__ == "__main__":
    main()
