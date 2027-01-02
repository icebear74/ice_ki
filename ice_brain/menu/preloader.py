"""CPU-only, verified model downloads into the actual module caches."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)


class DownloadCancelled(Exception):
    pass


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(json.dumps(value, ensure_ascii=True).encode())
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Preloader:
    def __init__(self, root, catalogs, settings):
        self.root = Path(root)
        self.state_file = self.root / "menu/downloads.json"
        self.settings = settings
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.cancelled = {}
        self.futures = {}
        self.last_saved = 0.0
        images = json.loads((Path(catalogs) / "images.json").read_text())
        chat = json.loads((Path(catalogs) / "chat.json").read_text())
        self.specs = {
            entry["name"]: {**entry, "kind": "checkpoint", "module": "images",
                            "name": entry["display_name"]}
            for entry in images["checkpoints"]
        }
        self.specs[chat["moe"]["id"]] = {**chat["moe"], "kind": "gguf", "module": "chat"}
        for entry in chat["snapshots"]:
            self.specs[entry["id"]] = {**entry, "kind": "snapshot", "module": "chat"}
        self.specs["image-translator"] = {
            "kind": "ollama", "module": "images", "name": images["ollama_model"],
        }
        self.states = {}
        for path in self.root.rglob(".ice-download-*.part"):
            if re.fullmatch(r"\.ice-download-[a-z0-9_]{8}\.part", path.name) and path.is_file():
                path.unlink()
        if self.state_file.exists():
            self.states = json.loads(self.state_file.read_text())
            for state in self.states.values():
                if state["state"] in {"queued", "downloading", "verifying"}:
                    state.update(state="error", error="Download durch Neustart unterbrochen; erneut starten.")
            self._save()

    def _save(self):
        atomic_json(self.state_file, self.states)
        self.last_saved = time.monotonic()

    def _update(self, model_id, **fields):
        with self.lock:
            self.states[model_id].update(fields)
            if "state" in fields or time.monotonic() - self.last_saved >= 0.5:
                self._save()

    def list(self):
        with self.lock:
            result = []
            for model_id, spec in self.specs.items():
                state = dict(self.states.get(model_id, {"state": "missing", "completed": 0, "total": None}))
                if state["state"] == "ready":
                    files = state.get("files", [])
                    if not files or any(not (self.root / item["path"]).is_file()
                                        or (self.root / item["path"]).stat().st_size != item["size"]
                                        for item in files):
                        state.update(state="missing", error="Cachedateien fehlen oder wurden veraendert.")
                result.append({"id": model_id, "name": spec["name"], "module": spec["module"], **state})
            return result

    def start(self, model_id):
        if model_id not in self.specs:
            raise ValueError("Unbekanntes Modell.")
        with self.lock:
            if model_id in self.futures and not self.futures[model_id].done():
                raise ValueError("Download ist bereits eingeplant.")
            self.cancelled[model_id] = threading.Event()
            previous = self.states.get(model_id, {})
            self.states[model_id] = {
                "state": "queued", "completed": 0, "total": None, "error": None,
                "cached_files": previous.get("files") or previous.get("cached_files", []),
                "revision": previous.get("revision"),
            }
            self._save()
            self.futures[model_id] = self.executor.submit(self._run, model_id)

    def cancel(self, model_id):
        with self.lock:
            if model_id not in self.cancelled or self.futures[model_id].done():
                raise ValueError("Kein laufender Download.")
            self.cancelled[model_id].set()

    def close(self):
        for event in self.cancelled.values():
            event.set()
        self.executor.shutdown(wait=True, cancel_futures=True)

    def _check_cancel(self, model_id):
        if self.cancelled[model_id].is_set():
            raise DownloadCancelled()

    def _open(self, url, token="", method=None):
        if not url.startswith(("https://huggingface.co/", "https://registry.ollama.ai/")):
            raise ValueError("Nicht erlaubte Modellquelle.")
        headers = {"User-Agent": "ice-brain-preloader"}
        if url.startswith("https://registry.ollama.ai/") and "/manifests/" in url:
            headers["Accept"] = "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json"
        request = urllib.request.Request(url, method=method, headers=headers)
        if token and url.startswith("https://huggingface.co/"):
            request.add_unredirected_header("Authorization", "Bearer " + token)
        try:
            return urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Modellquelle meldet HTTP {exc.code}; Zugang und Lizenzfreigabe pruefen.") from None
        except urllib.error.URLError:
            raise ValueError("Modellquelle nicht erreichbar; Netzwerk und DNS pruefen.") from None

    def _hf_files(self, spec, token):
        repo = spec["repo"]
        with self._open(f"https://huggingface.co/api/models/{repo}?blobs=true", token) as response:
            metadata = json.load(response)
        revision = metadata["sha"]
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("Ungueltige Modellrevision.")
        files = []
        for entry in metadata["siblings"]:
            name = entry["rfilename"]
            parts = PurePosixPath(name).parts
            if not parts or name.startswith("/") or ".." in parts or "\\" in name:
                raise ValueError("Ungueltiger Dateiname im Modellkatalog.")
            if spec["kind"] == "gguf":
                selected = name.lower().endswith(".gguf") and spec["quantization"] in name.lower()
            else:
                selected = (
                    parts[0] not in {"onnx", "openvino", "coreml", "tf"}
                    and name.endswith((".json", ".txt", ".model", ".safetensors"))
                )
            if not selected:
                continue
            size = entry["size"]
            sha256 = entry.get("lfs", {}).get("sha256")
            checksum = sha256 or entry["blobId"]
            if not isinstance(size, int) or size < 0 or not re.fullmatch(
                r"[a-f0-9]{64}" if sha256 else r"[a-f0-9]{40}", checksum
            ):
                raise ValueError("Modellquelle liefert keine gueltigen Groessen/Pruefsummen.")
            base = (self.root / "shared/models/moe" if spec["kind"] == "gguf" else
                    self.root / "chat/huggingface/hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision)
            files.append({"path": base / name, "size": size, "checksum": checksum,
                          "git": not sha256,
                          "url": f"https://huggingface.co/{repo}/resolve/{revision}/{urllib.parse.quote(name)}"})
        if not files or (spec["kind"] == "snapshot" and not any(
            str(item["path"]).endswith(".safetensors") for item in files
        )):
            raise ValueError("Keine passenden Modellgewichte im Katalog gefunden.")
        return sorted(files, key=lambda item: str(item["path"])), revision

    def _ollama_files(self, spec):
        name, tag = spec["name"].split(":")
        if not re.fullmatch(r"[a-z0-9.]+", name) or not re.fullmatch(r"[a-z0-9.]+", tag):
            raise ValueError("Ungueltiger Ollama-Modellname.")
        with self._open(f"https://registry.ollama.ai/v2/library/{name}/manifests/{tag}") as response:
            raw = response.read()
        manifest = json.loads(raw)
        files = []
        for layer in [manifest["config"], *manifest["layers"]]:
            digest = layer["digest"]
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest) or not isinstance(layer["size"], int) or layer["size"] < 0:
                raise ValueError("Ungueltige Ollama-Manifestdaten.")
            files.append({
                "path": self.root / "shared/models/ollama/models/blobs" / digest.replace(":", "-"),
                "checksum": digest[7:], "size": layer["size"], "git": False,
                "url": f"https://registry.ollama.ai/v2/library/{name}/blobs/{digest}",
            })
        if not files:
            raise ValueError("Ollama-Manifest ist leer.")
        manifest_path = self.root / "shared/models/ollama/models/manifests/registry.ollama.ai/library" / name / tag
        return files, manifest, manifest_path

    def _checksum(self, path, item, model_id=None):
        hasher = hashlib.sha1() if item["git"] else hashlib.sha256()
        if item["git"]:
            hasher.update(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                if model_id is not None:
                    self._check_cancel(model_id)
                hasher.update(chunk)
        return hasher.hexdigest()

    def _transfer(self, model_id, item, token, offset):
        self._check_cancel(model_id)
        target = item["path"]
        if not target.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Modellpfad verlaesst die gemeinsame Datenablage.")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            self._update(model_id, state="verifying", file=target.name)
            if (item["size"] is not None and target.stat().st_size != item["size"]) or self._checksum(target, item, model_id) != item["checksum"]:
                raise ValueError(f"{target.name}: vorhandene Datei hat falsche Pruefsumme; nicht ueberschrieben.")
            size = target.stat().st_size
            self._update(model_id, state="downloading", completed=offset + size)
            return size
        self._update(model_id, state="downloading", file=target.name)
        temporary = None
        try:
            with self._open(item["url"], token) as response:
                expected_size = item["size"]
                if expected_size is not None and shutil.disk_usage(target.parent).free < expected_size:
                    raise ValueError("Nicht genug freier Speicher fuer " + target.name)
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".ice-download-", suffix=".part",
                                                 delete=False) as output:
                    temporary = Path(output.name)
                    completed = 0
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        self._check_cancel(model_id)
                        output.write(chunk)
                        completed += len(chunk)
                        self._update(model_id, completed=offset + completed)
                    output.flush()
                    os.fsync(output.fileno())
            self._update(model_id, state="verifying")
            if (expected_size is not None and completed != expected_size) or self._checksum(temporary, item, model_id) != item["checksum"]:
                raise ValueError(target.name + ": Download-Pruefsumme oder Groesse stimmt nicht.")
            self._check_cancel(model_id)
            try:
                os.link(temporary, target)
            except FileExistsError:
                if self._checksum(target, item, model_id) != item["checksum"]:
                    raise ValueError(target.name + ": gleichzeitig angelegte Datei hat falsche Pruefsumme.") from None
            return completed
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _reuse(self, model_id, spec):
        files = self.states[model_id].get("cached_files", [])
        if not files or any(not (self.root / item["path"]).is_file()
                            or not item.get("checksum") for item in files):
            return False
        self._update(model_id, state="verifying", total=sum(item["size"] for item in files))
        completed = 0
        for item in files:
            path = self.root / item["path"]
            if not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError("Ungueltiger Cachepfad.")
            if path.stat().st_size != item["size"] or self._checksum(path, item, model_id) != item["checksum"]:
                raise ValueError(path.name + ": vorhandene Datei hat falsche Pruefsumme; nicht ueberschrieben.")
            completed += item["size"]
            self._update(model_id, completed=completed, file=path.name)
        revision = self.states[model_id].get("revision")
        if spec["kind"] == "snapshot":
            if not revision or not re.fullmatch(r"[a-f0-9]{40}", revision):
                return False
            refs = self.root / "chat/huggingface/hub" / ("models--" + spec["repo"].replace("/", "--")) / "refs"
            refs.mkdir(parents=True, exist_ok=True)
            refs.joinpath("main").write_text(revision)
        marker_dir = self.root / ("shared/models/moe" if spec["kind"] == "gguf" else "menu")
        atomic_json(marker_dir / f".ice-preloaded-{model_id}.json", {"files": files})
        self._update(model_id, state="ready", total=completed, files=files, error=None, file=None)
        return True

    def _run(self, model_id):
        spec = self.specs[model_id]
        try:
            self._check_cancel(model_id)
            if self._reuse(model_id, spec):
                return
            self._update(model_id, state="downloading")
            token = self.settings.get_internal("huggingface")
            revision = None
            manifest = None
            if spec["kind"] == "checkpoint":
                files = [{"path": self.root / "shared/models/checkpoints" / spec["filename"],
                          "url": spec["url"], "size": None, "checksum": spec["sha256"], "git": False}]
                with self._open(spec["url"], token, method="HEAD") as response:
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) > 0:
                        files[0]["size"] = int(length)
            elif spec["kind"] in {"gguf", "snapshot"}:
                files, revision = self._hf_files(spec, token)
            else:
                files, manifest, manifest_path = self._ollama_files(spec)
            total = sum(item["size"] for item in files) if all(item["size"] is not None for item in files) else None
            self._update(model_id, total=total)
            offset = 0
            verified = []
            for item in files:
                size = self._transfer(model_id, item, token, offset)
                offset += size
                verified.append({"path": str(item["path"].relative_to(self.root)), "size": size,
                                 "checksum": item["checksum"], "git": item["git"]})
            if spec["kind"] == "snapshot":
                refs = self.root / "chat/huggingface/hub" / ("models--" + spec["repo"].replace("/", "--")) / "refs"
                refs.mkdir(parents=True, exist_ok=True)
                refs.joinpath("main").write_text(revision)
            if manifest is not None:
                atomic_json(manifest_path, manifest)
                verified.append({"path": str(manifest_path.relative_to(self.root)), "size": manifest_path.stat().st_size})
                verified[-1].update(
                    checksum=hashlib.sha256(manifest_path.read_bytes()).hexdigest(), git=False
                )
            marker_dir = self.root / ("shared/models/moe" if spec["kind"] == "gguf" else "menu")
            atomic_json(marker_dir / f".ice-preloaded-{model_id}.json", {"files": verified})
            self._update(model_id, state="ready", completed=offset, total=offset,
                         files=verified, error=None, revision=revision, file=None)
        except DownloadCancelled:
            self._update(model_id, state="cancelled", error="Download abgebrochen.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.error("Model preload failed: %s (%s)", model_id, type(exc).__name__)
            self._update(model_id, state="error", error=str(exc))
