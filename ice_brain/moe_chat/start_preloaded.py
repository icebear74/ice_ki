"""Use the verified preloader cache for the integrated model server."""

import json
import os
from pathlib import Path
import sys


def model_path(directory):
    directory = Path(directory)
    marker = directory / ".ice-preloaded-chat-moe.json"
    if not marker.is_file():
        raise ValueError("MoE-Modell fehlt: zuerst im Ice-Brain-Menue vorladen.")
    files = []
    for item in json.loads(marker.read_text())["files"]:
        relative = Path(item["path"]).relative_to("shared/models/moe")
        file = directory / relative
        if not file.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Ungueltiger Modellpfad.")
        if not file.is_file() or file.stat().st_size != item["size"]:
            raise ValueError("MoE-Cache unvollstaendig: im Menue erneut pruefen.")
        files.append(file)
    if not files or any(file.suffix.lower() != ".gguf" for file in files):
        raise ValueError("Keine gueltigen GGUF-Modellgewichte im Cache.")
    return sorted(files)[0]


if __name__ == "__main__":
    try:
        arguments = sys.argv[1:]
        if "--hf-repo" not in arguments:
            arguments = ["--model", str(model_path("/data")), *arguments]
        os.execv("/app/llama-server", ["/app/llama-server", *arguments])
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
