from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from runtime import build_system_message, chunk_text, load_prompts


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


if __name__ == "__main__":
    unittest.main()
