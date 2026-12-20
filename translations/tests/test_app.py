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

    async def test_stream_reports_each_chunk_and_preserves_separators(self) -> None:
        request = app.TranslateRequest(text="Hello", target_language="en", system_prompt_id="custom")
        chunks = [("one", "\n\n"), ("two", "")]
        with (
            patch.object(app, "prepare_translation", return_value=("style", chunks)),
            patch.object(app.runtime, "translate", side_effect=["eins", "zwei"]),
        ):
            response = await app.translate_stream(request)
            events = [json.loads(part) async for part in response.body_iterator]

        self.assertEqual([event["type"] for event in events], ["start", "chunk", "chunk", "done"])
        self.assertEqual(events[0]["total"], 2)
        self.assertEqual([event["completed"] for event in events[1:3]], [1, 2])
        self.assertEqual("".join(event["translation"] for event in events[1:3]), "eins\n\nzwei")
        self.assertEqual(response.headers["x-accel-buffering"], "no")

    async def test_stream_reports_failure_without_claiming_success(self) -> None:
        request = app.TranslateRequest(text="Hello", target_language="en", system_prompt_id="custom")
        with (
            patch.object(app, "prepare_translation", return_value=("style", [("one", " "), ("two", "")])),
            patch.object(app.runtime, "translate", side_effect=["eins", RuntimeError("model error")]),
            self.assertLogs("app", level="ERROR"),
        ):
            response = await app.translate_stream(request)
            events = [json.loads(part) async for part in response.body_iterator]

        self.assertEqual([event["type"] for event in events], ["start", "chunk", "error"])
        self.assertIn("Abschnitt 2", events[-1]["detail"])


if __name__ == "__main__":
    unittest.main()
