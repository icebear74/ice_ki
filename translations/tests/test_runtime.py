from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from runtime import TranslationRuntime, build_system_message, chunk_text, load_prompts


class PromptConfigTests(unittest.TestCase):
    def test_reads_prompt_config_again_after_file_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            path.write_text(
                json.dumps([{"id": "first", "name": "First", "prompt": "First style"}]),
                encoding="utf-8",
            )
            self.assertEqual(load_prompts(path)[0]["id"], "first")

            path.write_text(
                json.dumps([{"id": "second", "name": "Second", "prompt": "Second style"}]),
                encoding="utf-8",
            )
            self.assertEqual(load_prompts(path)[0]["id"], "second")

    def test_rejects_duplicate_prompt_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            path.write_text(
                json.dumps([
                    {"id": "same", "name": "First", "prompt": "One"},
                    {"id": "same", "name": "Second", "prompt": "Two"},
                ]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_prompts(path)


class TranslationPreparationTests(unittest.TestCase):
    def test_chunks_long_text_at_sentence_boundaries(self) -> None:
        text = "First sentence. " * 120
        chunks = chunk_text(text, max_chars=120)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 120 for chunk, _ in chunks))
        self.assertTrue(all(chunk.strip() for chunk, _ in chunks))
        self.assertEqual(text, "".join(chunk + separator for chunk, separator in chunks))

    def test_auto_source_is_included_in_translation_instruction(self) -> None:
        message = build_system_message("auto", "en", "Keep the original tone.")
        self.assertIn("automatically identify it", message)
        self.assertIn("English", message)
        self.assertIn("Keep the original tone.", message)


class ModelLoadingStatusTests(unittest.TestCase):
    def test_loading_phases_and_success(self) -> None:
        runtime = TranslationRuntime("test/model")
        observed = []
        tokenizer_loader = Mock(side_effect=lambda *a, **kw: observed.append(runtime.status["phase"]))
        model = Mock()
        model_loader = Mock(side_effect=lambda *a, **kw: (observed.append(runtime.status["phase"]), model)[1])
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        torch.float16 = "float16"
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=tokenizer_loader)
        transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_loader)
        transformers.BitsAndBytesConfig = Mock()
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            with self.assertLogs("uvicorn.error", level="INFO") as logs:
                runtime.load()
        self.assertEqual(observed, ["tokenizer", "model"])
        self.assertEqual(runtime.status["state"], "ready")
        self.assertEqual(runtime.status["phase"], "ready")
        self.assertTrue(any("Loading tokenizer" in line for line in logs.output))
        self.assertTrue(any("Loading test/model on CUDA" in line for line in logs.output))

    def test_failure_retains_phase_and_error(self) -> None:
        runtime = TranslationRuntime("test/model")
        torch = types.ModuleType("torch")
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=Mock(side_effect=OSError("download failed")))
        transformers.AutoModelForCausalLM = Mock()
        transformers.BitsAndBytesConfig = Mock()
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            with self.assertLogs("uvicorn.error", level="ERROR"):
                runtime.load()
        self.assertEqual(runtime.status["state"], "error")
        self.assertEqual(runtime.status["phase"], "tokenizer")
        self.assertEqual(runtime.status["error"], "download failed")


if __name__ == "__main__":
    unittest.main()
