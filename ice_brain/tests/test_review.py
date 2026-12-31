import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workers import review


class ReviewTests(unittest.TestCase):
    def test_delete_does_not_require_temporal_metadata(self):
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps({"action": "delete", "reason": "Frage ist keine Vorliebe",
                        "evidence": "Kennst du die PDC?"}),
        ]
        result = review._proposals(manager, ["Kennst du die PDC?"], [
            ("user_memory", 8, "Mag PDC", "2026-01-01", "hobby", "permanent"),
        ])
        self.assertEqual([row[1] for row in result], ["delete"])

    def test_invalid_change_is_reported_instead_of_clean_result(self):
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps({"action": "replace", "proposed": "Mag Tee",
                        "reason": "Korrektur", "evidence": "Ich mag Tee"}),
            "[]",
        ]
        warnings = []
        self.assertEqual(review._proposals(manager, ["Ich mag Tee"], [
            ("user_memory", 1, "Mag Kaffee", "2026-01-01", "hobby", "permanent"),
        ], warnings=warnings), [])
        self.assertIn("Änderungsvorschlag ungültig", warnings[0])

    def test_revisions_and_new_facts_require_literal_user_evidence(self):
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps({"action": "replace", "proposed": "Mag Kräutertee",
                        "category": "preference", "temporal": "permanent", "ttl_hours": None,
                        "reason": "Präzisierung", "evidence": "Ich mag Kräutertee"}),
            json.dumps([
                {"content": "Mag Kräutertee", "category": "preference", "temporal": "permanent",
                 "ttl_hours": None, "evidence": "Ich mag Kräutertee"},
                {"content": "Mag Kaffee", "category": "preference", "temporal": "permanent",
                 "ttl_hours": None, "evidence": "Ich mag Kaffee"},
            ]),
            json.dumps([
                {"content": "Mag Achterbahnen", "category": "hobby", "temporal": "permanent",
                 "ttl_hours": None, "evidence": "Ich mag Achterbahnen"},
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
                        "temporal": "permanent", "ttl_hours": None,
                        "evidence": "ich fahre gerne Achterbahn"}),
            "[]",
        ]
        result = review._proposals(manager, ["ich fahre gerne Achterbahn"], [
            ("user_memory", 9, "Fährt gerne Achterbahn", "2026-01-01", "mood", "current"),
        ])
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0][1], result[0][6]), ("replace", "hobby"))

    def test_review_repairs_temporary_memories_and_preserves_one_time_experience(self):
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps({"action": "replace", "proposed": "Trinkt gerade Espresso",
                        "category": "activity", "temporal": "current", "ttl_hours": 8,
                        "reason": "Aktuelle Handlung",
                        "evidence": "Ich trinke grade einen espresso"}),
            json.dumps({"action": "replace", "proposed": "Fährt gerne Achterbahn",
                        "category": "hobby", "temporal": "permanent", "ttl_hours": None,
                        "reason": "Dauerhafte Vorliebe",
                        "evidence": "ich gerne Achterbahn fahre"}),
            '{"action":"keep"}',
            "[]", "[]",
        ]
        result = review._proposals(manager, [
            "Ich trinke grade einen espresso .. magst du das auch ?",
            "wusstest du das ich gerne Achterbahn fahre ? Meine Lieblingsachterbahnen sind Taron und Voltron",
        ], [
            ("user_memory", 2, "Trinkt gerade einen Espresso", "2026-01-01", "preference", "current"),
            ("user_memory", 4, "Wusste du das ich gerne Achterbahn fahre?", "2026-01-01", "mood", "current"),
            ("user_memory", 5, "Lieblingsachterbahnen sind Taron und Voltron", "2026-01-01", "preference", "permanent"),
        ])
        self.assertEqual([(r[1], r[5], r[6]) for r in result], [
            ("replace", "Trinkt gerade Espresso", "activity"),
            ("replace", "Fährt gerne Achterbahn", "hobby"),
        ])
        self.assertEqual([(r[10], r[11]) for r in result], [("current", 8), ("permanent", None)])
        self.assertEqual(manager.chat_completion.call_count, 5)


if __name__ == "__main__":
    unittest.main()
