from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

import main as webui_main


class TranslatePromptTests(unittest.IsolatedAsyncioTestCase):
    async def test_translation_requests_cpu_and_fourteen_threads(self) -> None:
        response = unittest.mock.Mock(status_code=200)
        response.json.return_value = {"message": {"content": "translated"}}
        client = AsyncMock()
        client.__aenter__.return_value.post.return_value = response
        with patch.object(webui_main.httpx, "AsyncClient", return_value=client):
            self.assertEqual(await webui_main._call_ollama_raw("text", "model"), "translated")
        options = client.__aenter__.return_value.post.await_args.kwargs["json"]["options"]
        self.assertEqual(options["num_gpu"], 0)
        self.assertEqual(options["num_thread"], webui_main.OLLAMA_CPU_THREADS)

    async def test_generate_fallback_also_requests_cpu(self) -> None:
        chat = unittest.mock.Mock(status_code=404)
        generate = unittest.mock.Mock(status_code=200)
        generate.json.return_value = {"response": "translated"}
        client = AsyncMock()
        client.__aenter__.return_value.post.side_effect = [chat, generate]
        with patch.object(webui_main.httpx, "AsyncClient", return_value=client):
            self.assertEqual(await webui_main._call_ollama_raw("text", "model"), "translated")
        for call in client.__aenter__.return_value.post.await_args_list:
            self.assertEqual(call.kwargs["json"]["options"]["num_gpu"], 0)
            self.assertEqual(call.kwargs["json"]["options"]["num_thread"], webui_main.OLLAMA_CPU_THREADS)

    async def test_translate_preserves_double_quoted_text(self) -> None:
        prompt_de = 'Erstelle ein Banner mit dem Text "Hallo Welt" in einem Wald'
        translated_raw = 'Create a banner in a forest displaying the exact text __ICEKI_LITERAL_0__'

        with patch.object(
            webui_main,
            "_call_ollama_raw",
            AsyncMock(return_value=translated_raw),
        ) as ollama_mock:
            translated = await webui_main._translate_german_to_english(prompt_de, "demo-model")

        self.assertEqual(
            translated,
            'Create a banner in a forest displaying the exact text "Hallo Welt"',
        )
        instruction = ollama_mock.await_args.args[0]
        self.assertIn("__ICEKI_LITERAL_0__", instruction)
        self.assertNotIn('"Hallo Welt"', instruction)

    async def test_refine_translation_restores_masked_context_and_changes(self) -> None:
        context_prompt = 'Create a banner in a forest displaying the exact text "Hallo Welt"'
        prompt_de = 'Ersetze den Text durch "Guten Morgen" und mache den Hintergrund dunkler'
        translated_raw = (
            "Create a banner in a darker forest displaying the exact text __ICEKI_LITERAL_0__"
        )

        with patch.object(
            webui_main,
            "_call_ollama_raw",
            AsyncMock(return_value=translated_raw),
        ) as ollama_mock:
            translated = await webui_main._translate_german_to_english(
                prompt_de,
                "demo-model",
                context_prompt=context_prompt,
            )

        self.assertEqual(
            translated,
            'Create a banner in a darker forest displaying the exact text "Guten Morgen"',
        )
        instruction = ollama_mock.await_args.args[0]
        self.assertIn("__ICEKI_LITERAL_0__", instruction)
        self.assertIn("__ICEKI_LITERAL_1__", instruction)
        self.assertNotIn('"Hallo Welt"', instruction)
        self.assertNotIn('"Guten Morgen"', instruction)
