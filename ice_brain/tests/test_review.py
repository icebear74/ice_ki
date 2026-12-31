import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workers import review


class ReviewTests(unittest.TestCase):
    def test_revisions_and_new_facts_require_literal_user_evidence(self):
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps({"action": "replace", "proposed": "Mag Kräutertee",
                        "reason": "Präzisierung", "evidence": "Ich mag Kräutertee"}),
            json.dumps([
                {"content": "Mag Kräutertee", "category": "preference", "evidence": "Ich mag Kräutertee"},
                {"content": "Mag Achterbahnen", "category": "hobby", "evidence": "Ich mag Achterbahnen"},
                {"content": "Mag Kaffee", "category": "preference", "evidence": "Ich mag Kaffee"},
            ]),
        ]
        result = review._proposals(manager, ["Ich mag Kräutertee", "Ich mag Achterbahnen"], [
            ("user_memory", 9, "Mag Tee", "2026-01-01"),
        ])
        self.assertEqual([row[1] for row in result], ["replace", "add"])
        self.assertEqual(result[0][5], "Mag Kräutertee")
        self.assertNotIn("Kaffee", str(result))

    def test_no_conversation_is_not_silently_reported_as_reviewed(self):
        with self.assertRaisesRegex(ValueError, "Keine gespeicherten Nutzernachrichten"):
            review._proposals(Mock(), [], [])

    def test_invalid_model_output_fails_instead_of_deleting(self):
        manager = Mock()
        manager.chat_completion.return_value = "{}"
        with self.assertRaisesRegex(ValueError, "ungültige Analyse"):
            review._proposals(manager, ["Text"], [("user_memory", 1, "Fakt", "2026-01-01")])


if __name__ == "__main__":
    unittest.main()
