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
            ("user_memory", 9, "Mag Tee", "2026-01-01", "preference", "permanent"),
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
            review._proposals(manager, ["Text"], [("user_memory", 1, "Fakt", "2026-01-01", "personal", "permanent")])

    def test_invalid_link_is_kept_with_warning_and_other_facts_are_reviewed(self):
        manager = Mock()
        manager.chat_completion.side_effect = ['{"action":"keep"}', '{"action":"unknown"}', 'not json', '[]']
        warnings = []
        result = review._proposals(
            manager, ["Meine Lieblingsbahnen sind Taron und Voltron"],
            [("user_memory", 1, "Mag Züge", "2026-01-01", "hobby", "permanent")],
            [("memory_knowledge_link", 1, "Mag Züge", "2026-01-01", 3, "Tee", "Getränk")],
            warnings,
        )
        self.assertEqual(len(warnings), 1)
        self.assertEqual([row[1] for row in result], ["add"])
        self.assertEqual(result[0][5], "Lieblingsbahnen sind Taron und Voltron")

    def test_retry_invalid_link_then_accept_valid_action(self):
        manager = Mock()
        manager.chat_completion.side_effect = ['[]', '{"action":"unlink","reason":"Falsches Thema"}', '[]']
        result = review._proposals(
            manager, ["Ich mag Züge"], [],
            [("memory_knowledge_link", 1, "Mag Züge", "2026-01-01", 3, "Tee", "Getränk")],
        )
        self.assertEqual([row[1] for row in result], ["unlink"])

    def test_metadata_only_preference_correction_is_reviewable(self):
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps({"action": "replace", "proposed": "Fährt gerne Achterbahn",
                        "category": "hobby", "reason": "Dauerhafte Vorliebe",
                        "evidence": "ich fahre gerne Achterbahn"}),
            "[]",
        ]
        result = review._proposals(manager, ["ich fahre gerne Achterbahn"], [
            ("user_memory", 9, "Fährt gerne Achterbahn", "2026-01-01", "mood", "current"),
        ])
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0][1], result[0][6]), ("replace", "hobby"))


if __name__ == "__main__":
    unittest.main()
