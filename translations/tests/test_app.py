from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

import app


class TranslationApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_config_reads_updated_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            with patch.object(app, "PROMPTS_FILE", path):
                path.write_text(
                    json.dumps([{"id": "first", "name": "First", "prompt": "One"}]),
                    encoding="utf-8",
                )
                first = await app.config()
                path.write_text(
                    json.dumps([{"id": "second", "name": "Second", "prompt": "Two"}]),
                    encoding="utf-8",
                )
                second = await app.config()

        self.assertEqual(first["prompts"][0]["id"], "first")
        self.assertEqual(second["prompts"][0]["id"], "second")

    async def test_auto_source_and_selected_style_reach_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            path.write_text(
                json.dumps([{"id": "custom", "name": "Custom", "prompt": "Keep technical terms."}]),
                encoding="utf-8",
            )
            request = app.TranslateRequest(
                text="A technical paragraph.",
                source_language="auto",
                target_language="de",
                system_prompt_id="custom",
            )
            ready = {"state": "ready", "loaded": True, "error": None, "model": "test"}
            with (
                patch.object(app, "PROMPTS_FILE", path),
                patch.object(type(app.runtime), "status", new_callable=PropertyMock, return_value=ready),
                patch.object(app.runtime, "translate", return_value="Ein technischer Absatz.") as translate,
            ):
                result = await app.translate(request)

        self.assertEqual(result["translation"], "Ein technischer Absatz.")
        system_message = translate.call_args.args[1]
        self.assertIn("automatically identify it", system_message)
        self.assertIn("Keep technical terms.", system_message)


if __name__ == "__main__":
    unittest.main()
