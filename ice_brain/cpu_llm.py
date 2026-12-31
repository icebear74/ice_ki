"""Small model for routing and background tasks."""

import logging
import threading

logger = logging.getLogger(__name__)


class CpuLLMManager:
    compact_memory_extraction = True

    def __init__(self, model_id: str, threads: int = 4, device: str = "cpu") -> None:
        if device != "cpu" and device != "cuda" and not (
            device.startswith("cuda:") and device[5:].isdigit()
        ):
            raise ValueError("Das Hintergrundmodell unterstützt nur CPU oder CUDA.")
        self.model_id = model_id
        self.threads = threads
        self.device = device
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        with self.lock:
            if self.model is not None:
                return
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            torch.set_num_threads(self.threads)
            if self.device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA ist für das Hintergrundmodell konfiguriert, aber nicht verfügbar.")
            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            model_kwargs = {"torch_dtype": torch.float16} if self.device.startswith("cuda") else {}
            model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
            model.to(self.device)
            model.eval()
            self.tokenizer = tokenizer
            self.model = model
            self.ready.set()
            logger.info("Small background model loaded on %s: %s", self.device, self.model_id)

    def wait_until_ready(self, timeout: float) -> bool:
        return self.ready.wait(timeout)

    def is_ready(self, model_name: str) -> bool:
        return model_name in ("main", "router") and self.model is not None

    def chat_completion(self, model_name, messages, temperature=0.0, max_tokens=512):
        if not self.is_ready(model_name):
            raise RuntimeError("Small background model is not ready")
        import torch

        with self.lock:
            inputs = self.tokenizer.apply_chat_template(
                [{"role": m.role, "content": m.content} for m in messages],
                tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=False,
            ).to(self.device)
            with torch.inference_mode():
                output = self.model.generate(
                    inputs, max_new_tokens=max_tokens, do_sample=temperature > 0,
                    **({"temperature": temperature} if temperature > 0 else {}),
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            return self.tokenizer.decode(
                output[0, inputs.shape[-1]:].cpu(), skip_special_tokens=True,
            ).strip()
