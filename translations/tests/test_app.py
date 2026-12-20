from __future__ import annotations

import json
import asyncio
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

import app
from q8_runtime import Q8TranslationRuntime
from runtime import TranslationCancelled, TranslationResult, TranslationTruncated


class TranslationApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_q8_streams_through_existing_api(self) -> None:
        runtime = Q8TranslationRuntime("example/model")
        runtime._state = "ready"

        class FakeModel:
            n_tokens = 10

            def create_chat_completion(self, **kwargs):
                yield {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]}
                self.n_tokens = 11
                yield {"choices": [{"delta": {"content": "Hallo"}, "finish_reason": None}]}
                yield {"choices": [{"delta": {}, "finish_reason": "stop"}]}

        runtime._model = FakeModel()
        request = app.TranslateRequest(text="Hello", target_language="de", system_prompt_id="custom")
        with (
            patch.object(app, "runtime", runtime),
            patch.object(app, "prepare_translation", return_value=("style", [("Hello", "")])),
        ):
            response = await app.translate_stream(request)
            events = [json.loads(part) async for part in response.body_iterator]
        self.assertEqual([event["type"] for event in events], ["start", "partial", "chunk", "done"])
        self.assertEqual(events[1]["text"], "Hallo")
        self.assertEqual(events[2]["translation"], "Hallo")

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
                patch.object(app.runtime, "translate", return_value=TranslationResult("Ein technischer Absatz.", 4, 5, 1.0)) as translate,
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
            patch.object(app.runtime, "translate", side_effect=[TranslationResult("eins", 2, 1, 0.5), TranslationResult("zwei", 2, 1, 0.5)]),
        ):
            response = await app.translate_stream(request)
            events = [json.loads(part) async for part in response.body_iterator]

        self.assertEqual([event["type"] for event in events], ["start", "chunk", "chunk", "done"])
        self.assertEqual(events[0]["total"], 2)
        self.assertEqual([event["completed"] for event in events[1:3]], [1, 2])
        self.assertEqual("".join(event["translation"] for event in events[1:3]), "eins\n\nzwei")
        self.assertEqual(events[1]["output_tokens"], 1)
        self.assertEqual(events[1]["elapsed_seconds"], 0.5)
        self.assertEqual(response.headers["x-accel-buffering"], "no")

    async def test_stream_reports_failure_without_claiming_success(self) -> None:
        request = app.TranslateRequest(text="Hello", target_language="en", system_prompt_id="custom")
        with (
            patch.object(app, "prepare_translation", return_value=("style", [("one", " "), ("two", "")])),
            patch.object(app.runtime, "translate", side_effect=[TranslationResult("eins", 2, 1, 0.5), RuntimeError("model error")]),
            self.assertLogs("app", level="ERROR"),
        ):
            response = await app.translate_stream(request)
            events = [json.loads(part) async for part in response.body_iterator]

        self.assertEqual([event["type"] for event in events], ["start", "chunk", "error"])
        self.assertIn("Abschnitt 2", events[-1]["detail"])

    async def test_stream_cancellation_stops_job_and_cleans_up(self) -> None:
        request = app.TranslateRequest(text="Hello", target_language="en", system_prompt_id="custom")
        def cancelled_translation(chunk, message, cancel_event, on_text):
            self.assertTrue(cancel_event.is_set())
            raise TranslationCancelled()

        with (
            patch.object(app, "prepare_translation", return_value=("style", [("one", "")])),
            patch.object(app.runtime, "translate", side_effect=cancelled_translation),
        ):
            response = await app.translate_stream(request)
            stream = response.body_iterator
            start = json.loads(await anext(stream))
            self.assertEqual(await app.cancel_translation(start["job_id"]), {"status": "cancelling"})
            events = [json.loads(part) async for part in stream]
        self.assertEqual(events, [{"type": "cancelled"}])
        self.assertNotIn(start["job_id"], app.active_translations)

    async def test_disconnect_signals_running_generation(self) -> None:
        request = app.TranslateRequest(text="Hello", target_language="en", system_prompt_id="custom")
        started = threading.Event()
        def wait_for_cancel(chunk, message, cancel_event, on_text):
            started.set()
            if not cancel_event.wait(timeout=3):
                raise RuntimeError("cancel event not set")
            raise TranslationCancelled()

        with (
            patch.object(app, "prepare_translation", return_value=("style", [("one", "")])),
            patch.object(app.runtime, "translate", side_effect=wait_for_cancel),
        ):
            response = await app.translate_stream(request)
            stream = response.body_iterator
            start = json.loads(await anext(stream))
            running = asyncio.create_task(anext(stream))
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            running.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(running, 3)
            self.assertNotIn(start["job_id"], app.active_translations)

    async def test_stream_reports_truncation_and_partial_text(self) -> None:
        request = app.TranslateRequest(text="Hello", target_language="en", system_prompt_id="custom")
        with (
            patch.object(app, "prepare_translation", return_value=("style", [("one", "")])),
            patch.object(app.runtime, "translate", side_effect=TranslationTruncated("Teiltext")),
        ):
            response = await app.translate_stream(request)
            events = [json.loads(part) async for part in response.body_iterator]
        self.assertEqual([event["type"] for event in events], ["start", "truncated"])
        self.assertEqual(events[-1]["translation"], "Teiltext")
        self.assertIn("unvollständig", events[-1]["detail"])

    async def test_partial_text_arrives_before_chunk_completion(self) -> None:
        request = app.TranslateRequest(text="Hello", target_language="en", system_prompt_id="custom")
        def generate(chunk, message, cancel_event, on_text):
            on_text("Hallo ")
            on_text("Welt")
            return TranslationResult("Hallo Welt", 2, 2, 1)

        with (
            patch.object(app, "prepare_translation", return_value=("style", [("one", "")])),
            patch.object(app.runtime, "translate", side_effect=generate),
        ):
            response = await app.translate_stream(request)
            events = [json.loads(part) async for part in response.body_iterator]
        self.assertEqual([event["type"] for event in events], ["start", "partial", "partial", "chunk", "done"])
        self.assertEqual("".join(event["text"] for event in events[1:3]), "Hallo Welt")

    async def test_requested_chunk_size_is_used(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            path.write_text(json.dumps([{"id": "p", "name": "P", "prompt": "style"}]))
            request = app.TranslateRequest(text="x" * 8001, source_language="en", target_language="de", system_prompt_id="p", chunk_chars=8000)
            ready = {"loaded": True}
            with (
                patch.object(app, "PROMPTS_FILE", path),
                patch.object(type(app.runtime), "status", new_callable=PropertyMock, return_value=ready),
            ):
                _, chunks = app.prepare_translation(request)
        self.assertEqual([len(chunk) for chunk, _ in chunks], [8000, 1])


if __name__ == "__main__":
    unittest.main()
