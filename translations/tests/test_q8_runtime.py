import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch

from q8_runtime import MODEL_FILENAME, Q8TranslationRuntime
from runtime import TranslationCancelled, TranslationTruncated


class Q8RuntimeTests(unittest.TestCase):
    def test_loads_q8_model_on_gpu_with_embedded_chat_template(self):
        runtime = Q8TranslationRuntime("example/model")
        model = Mock(metadata={"tokenizer.chat_template": "template"})
        llama = types.ModuleType("llama_cpp")
        llama.Llama = Mock(return_value=model)
        llama.llama_supports_gpu_offload = lambda: True
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = Mock(return_value="/cache/model.gguf")
        with patch.dict(sys.modules, {"torch": torch, "llama_cpp": llama, "huggingface_hub": hub}):
            runtime.load()
        self.assertEqual(runtime.status["state"], "ready")
        self.assertEqual(runtime.status["precision"], "q8")
        hub.hf_hub_download.assert_called_once_with(repo_id="example/model", filename=MODEL_FILENAME)
        self.assertEqual(llama.Llama.call_args.kwargs["n_gpu_layers"], -1)
        self.assertEqual(llama.Llama.call_args.kwargs["n_ctx"], 8192)

    def test_fails_without_gpu_or_model_chat_template(self):
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        llama = types.ModuleType("llama_cpp")
        llama.Llama = Mock(return_value=Mock(metadata={}))
        llama.llama_supports_gpu_offload = lambda: True
        hub = types.ModuleType("huggingface_hub")
        hub.hf_hub_download = Mock(return_value="/cache/model.gguf")
        with patch.dict(sys.modules, {"torch": torch, "llama_cpp": llama, "huggingface_hub": hub}):
            runtime = Q8TranslationRuntime("example/model")
            with self.assertLogs("uvicorn.error", level="ERROR"):
                runtime.load()
            self.assertEqual(runtime.status["state"], "error")
            hub.hf_hub_download.assert_not_called()
            torch.cuda.is_available = lambda: True
            runtime = Q8TranslationRuntime("example/model")
            with self.assertLogs("uvicorn.error", level="ERROR"):
                runtime.load()
            self.assertEqual(runtime.status["state"], "error")
            self.assertIn("no chat template", runtime.status["error"])

    def ready_runtime(self):
        runtime = Q8TranslationRuntime("example/model")
        runtime._state = "ready"
        runtime._model = Mock(n_tokens=10)
        return runtime

    def test_streams_and_returns_model_token_counts(self):
        runtime = self.ready_runtime()

        def events():
            yield {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}
            runtime._model.n_tokens = 11
            yield {"choices": [{"delta": {"content": "Hallo"}, "finish_reason": None}]}
            runtime._model.n_tokens = 12
            yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

        runtime._model.create_chat_completion.return_value = events()
        streamed = []
        result = runtime.translate("Hello", "Translate", on_text=streamed.append)
        self.assertEqual(streamed, ["Hallo"])
        self.assertEqual(result.text, "Hallo")
        self.assertEqual((result.input_tokens, result.output_tokens), (10, 3))
        options = runtime._model.create_chat_completion.call_args.kwargs
        self.assertEqual(options["messages"][0]["content"], "Translate")
        self.assertEqual(options["messages"][1]["content"], "Hello")
        self.assertTrue(options["stream"])

    def test_context_or_output_limit_reports_truncation(self):
        runtime = self.ready_runtime()
        runtime._model.create_chat_completion.return_value = iter([
            {"choices": [{"delta": {"content": "Teil"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
        ])
        # The real binding returns a generator, whose close method releases its state.
        runtime._model.create_chat_completion.return_value = (event for event in runtime._model.create_chat_completion.return_value)
        with self.assertRaises(TranslationTruncated) as caught:
            runtime.translate("Hello", "Translate")
        self.assertEqual(caught.exception.partial, "Teil")

    def test_input_larger_than_context_is_reported_as_truncated(self):
        runtime = self.ready_runtime()

        def events():
            raise ValueError("Requested tokens (9000) exceed context window of 8192")
            yield

        runtime._model.create_chat_completion.return_value = events()
        with self.assertRaises(TranslationTruncated):
            runtime.translate("Hello", "Translate")

    def test_cancellation_closes_stream(self):
        runtime = self.ready_runtime()
        cancel = threading.Event()
        closed = []

        def events():
            try:
                yield {"choices": [{"delta": {"content": "Hallo"}, "finish_reason": None}]}
                cancel.set()
                yield {"choices": [{"delta": {"content": " Welt"}, "finish_reason": None}]}
            finally:
                closed.append(True)

        runtime._model.create_chat_completion.return_value = events()
        with self.assertRaises(TranslationCancelled):
            runtime.translate("Hello", "Translate", cancel)
        self.assertEqual(closed, [True])


if __name__ == "__main__":
    unittest.main()
