from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
import threading
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from runtime import TranslationCancelled, TranslationRuntime, TranslationTruncated, build_system_message, chunk_text, load_prompts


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

    def test_early_paragraph_does_not_create_tiny_chunk(self) -> None:
        text = "Intro.\n\n" + ("Long sentence. " * 20)
        chunks = chunk_text(text, max_chars=120)
        self.assertGreaterEqual(len(chunks[0][0]), 60)
        self.assertEqual(text, "".join(chunk + separator for chunk, separator in chunks))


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
        self.assertIn("quantization_config", model_loader.call_args.kwargs)

    def test_fp16_loads_without_quantization_on_gpu(self) -> None:
        runtime = TranslationRuntime("test/model", "fp16")
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        torch.float16 = "float16"
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=Mock())
        model_loader = Mock()
        transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_loader)
        transformers.BitsAndBytesConfig = Mock()
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            runtime.load()
        self.assertEqual(runtime.status["state"], "ready")
        self.assertEqual(runtime.status["precision"], "fp16")
        self.assertEqual(model_loader.call_args.kwargs["dtype"], "float16")
        self.assertEqual(model_loader.call_args.kwargs["device_map"], {"": 0})
        self.assertNotIn("quantization_config", model_loader.call_args.kwargs)
        transformers.BitsAndBytesConfig.assert_not_called()

    def test_default_still_falls_back_to_fp32_on_cpu(self) -> None:
        runtime = TranslationRuntime("test/model")
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.float32 = "float32"
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=Mock())
        model_loader = Mock()
        transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_loader)
        transformers.BitsAndBytesConfig = Mock()
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            with self.assertLogs("uvicorn.error", level="WARNING"):
                runtime.load()
        self.assertEqual(runtime.status["state"], "ready")
        self.assertEqual(model_loader.call_args.kwargs["dtype"], "float32")
        self.assertEqual(model_loader.call_args.kwargs["device_map"], "cpu")

    def test_fp16_fails_explicitly_without_cuda_or_when_gpu_is_full(self) -> None:
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.float16 = "float16"
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=Mock())
        model_loader = Mock(side_effect=RuntimeError("CUDA out of memory"))
        transformers.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_loader)
        transformers.BitsAndBytesConfig = Mock()
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            runtime = TranslationRuntime("test/model", "fp16")
            with self.assertLogs("uvicorn.error", level="ERROR"):
                runtime.load()
            self.assertEqual(runtime.status["state"], "error")
            self.assertIn("requires CUDA", runtime.status["error"])
            model_loader.assert_not_called()

            torch.cuda.is_available = lambda: True
            runtime = TranslationRuntime("test/model", "fp16")
            with self.assertLogs("uvicorn.error", level="ERROR"):
                runtime.load()
            self.assertEqual(runtime.status["state"], "error")
            self.assertIn("out of memory", runtime.status["error"])
            self.assertEqual(model_loader.call_count, 1)

    def test_invalid_precision_fails(self) -> None:
        runtime = TranslationRuntime("test/model", "fp8")
        with self.assertLogs("uvicorn.error", level="ERROR"):
            runtime.load()
        self.assertEqual(runtime.status["state"], "error")
        self.assertIn("Unsupported MODEL_PRECISION", runtime.status["error"])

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


class GenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runtime = TranslationRuntime("test/model")
        self.runtime._tokenizer = Mock()
        inputs = Mock()
        inputs.shape = (1, 2)
        inputs.to.return_value = inputs
        self.runtime._tokenizer.apply_chat_template.return_value = inputs
        self.runtime._tokenizer.decode.return_value = "translated"
        self.runtime._model = Mock()
        self.runtime._model.device = "cuda:0"
        self.runtime._model.generation_config.eos_token_id = 9
        torch = types.ModuleType("torch")
        torch.inference_mode = nullcontext
        transformers = types.ModuleType("transformers")
        transformers.StoppingCriteria = type("StoppingCriteria", (), {})
        transformers.StoppingCriteriaList = list
        self.modules = patch.dict(sys.modules, {"torch": torch, "transformers": transformers})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_detects_limit_without_eos_but_accepts_eos_at_limit(self) -> None:
        class Token(int):
            def item(self):
                return int(self)

        with patch("runtime.MAX_OUTPUT_TOKENS", 3):
            self.runtime._model.generate.return_value = [[0, 0, Token(1), Token(2), Token(3)]]
            with self.assertRaises(TranslationTruncated) as caught:
                self.runtime.translate("text", "style")
            self.assertEqual(caught.exception.partial, "translated")
            self.runtime._model.generate.return_value = [[0, 0, Token(1), Token(2), Token(9)]]
            result = self.runtime.translate("text", "style")
            self.assertEqual(result.text, "translated")
            self.assertEqual(result.input_tokens, 2)
            self.assertEqual(result.output_tokens, 3)

    def test_cancellation_reaches_stopping_criterion(self) -> None:
        cancelled = threading.Event()
        def generate(*args, **kwargs):
            criterion = kwargs["stopping_criteria"][0]
            self.assertFalse(criterion(None, None))
            cancelled.set()
            self.assertTrue(criterion(None, None))
            return [[0, 0, 1]]
        self.runtime._model.generate.side_effect = generate
        with self.assertRaises(TranslationCancelled):
            self.runtime.translate("text", "style", cancelled)

    def test_streamer_emits_generated_text(self) -> None:
        transformers = sys.modules["transformers"]

        class FakeTextStreamer:
            def __init__(self, tokenizer, **kwargs):
                self.options = kwargs

        transformers.TextStreamer = FakeTextStreamer
        emitted = []
        def generate(*args, **kwargs):
            streamer = kwargs["streamer"]
            self.assertTrue(streamer.options["skip_prompt"])
            streamer.on_finalized_text("Hallo ")
            streamer.on_finalized_text("Welt")
            return [[0, 0, 1]]
        self.runtime._model.generate.side_effect = generate
        result = self.runtime.translate("text", "style", on_text=emitted.append)
        self.assertEqual(emitted, ["Hallo ", "Welt"])
        self.assertEqual(result.text, "translated")


if __name__ == "__main__":
    unittest.main()
