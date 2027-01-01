import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workers import review


class ReviewTests(unittest.TestCase):
    def test_rebuild_batches_cover_history_without_exceeding_prompt_limit(self):
        messages = ["a" * 5000, "b" * 5000, "c" * 5000, "d"] + ["short"] * 41
        batches = list(review._rebuild_batches(messages))
        self.assertEqual([message for batch in batches for message in batch], messages)
        self.assertTrue(all(sum(map(len, batch)) <= review.MAX_TEXT for batch in batches))
        self.assertTrue(all(len(batch) <= review.MAX_REBUILD_BATCH_MESSAGES for batch in batches))

    def test_contextual_correction_is_resolved_only_with_clear_adjacent_person(self):
        messages = [
            "Anna Beispiel hat sogar 3 Brüder und ist 40 Jahre alt.",
            "Ich habe mich vertan, meine Bekannte hat 4 Brüder.",
        ]
        check = review._relation_evidence_is_grounded
        self.assertTrue(check(messages, "Anna Beispiel", "Anna Beispiel hat 4 Brüder", messages[1]))
        self.assertFalse(check(messages, "Anna Beispiel", "Anna Beispiel hat 3 Brüder", messages[0]))
        self.assertFalse(check([messages[0], "Ich mag Tee", messages[1]], "Anna Beispiel", "Anna Beispiel hat 4 Brüder", messages[1]))
        self.assertFalse(check(messages + ["Sie hat 5 Brüder"], "Anna Beispiel", "Anna Beispiel hat 4 Brüder", messages[1]))
        self.assertFalse(check([messages[0] + " Maria hat zwei Schwestern.", "Sie hat 4 Brüder"],
                               "Anna Beispiel", "Anna Beispiel hat 4 Brüder", "Sie hat 4 Brüder"))
        self.assertTrue(check([messages[0], "Sie hat sogar 4 Brüder"], "Anna Beispiel",
                              "Anna Beispiel hat 4 Brüder", "Sie hat sogar 4 Brüder"))

    def test_supported_residence_and_corrected_relation_are_not_deletion_hints(self):
        messages = [
            "Ich wohne in Dinslaken. Das ist in der Nähe von Duisburg.",
            "Anna Beispiel hat sogar 3 Brüder und ist 40 Jahre alt.",
            "Ich habe mich vertan, meine Bekannte hat 4 Brüder.",
        ]
        memories = [
            ("user_memory", 6, "Wohnt in Dinslaken, Dinslaken, Kreis Wesel", "date", "location", "permanent"),
            ("relation_memory", 7, "Anna Beispiel hat 4 Brüder", "date", "relationship", "permanent"),
            ("user_memory", 8, "In der Nähe von Duisburg", "date", "location", "permanent"),
            ("user_memory", 9, "Mag Tee", "date", "preference", "permanent"),
        ]
        def response(_manager, prompt):
            if "\nErinnerung: " in prompt:
                return {"action": "delete", "reason": "Bitte prüfen", "evidence": "kein Beleg"}
            return []

        warnings = []
        with patch("workers.review._json_response", side_effect=response):
            result = review._proposals(Mock(), messages, memories, warnings=warnings)
        self.assertEqual([(row[1], row[2]) for row in result], [("delete", 8), ("delete", 9)])
        self.assertTrue(all("Kein passendes Gesprächszitat" in row[7] for row in result))
        self.assertEqual(len(warnings), 2)

    def test_extraction_does_not_duplicate_residence_or_store_acquaintance_as_user(self):
        message = "Ich wohne in Dinslaken. Ich habe mich vertan, meine Bekannte hat 4 Brüder."
        memories = [
            ("user_memory", 6, "Wohnt in Dinslaken, Dinslaken, Kreis Wesel (📍 51.5624, 6.7345)",
             "date", "location", "permanent"),
        ]
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps({"action": "keep"}),
            json.dumps([
                {"content": "hat 4 Brüder", "category": "personal", "temporal": "permanent",
                 "ttl_hours": None, "evidence": "meine Bekannte hat 4 Brüder"},
                {"content": "Wohnt in Dinslaken", "category": "location", "temporal": "permanent",
                 "ttl_hours": None, "evidence": "Ich wohne in Dinslaken"},
            ]),
        ]
        warnings = []
        result = review._proposals(manager, [message], memories, warnings=warnings)
        self.assertEqual(result, [])
        self.assertIn("Drittpersonen-Aussage", "\n".join(warnings))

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

    def test_new_memory_requires_matching_first_person_evidence(self):
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps([{
                "content": "Mag Tee", "category": "preference", "temporal": "permanent",
                "ttl_hours": None, "evidence": "magst du das auch",
            }]),
            json.dumps([{
                "content": "Andrea Kaiser ist 40 Jahre alt", "category": "personal",
                "temporal": "permanent", "ttl_hours": None,
                "evidence": "ich unterhalte mich grade mit einer bekannten die andrea kaiser heißt",
            }]),
        ]
        warnings = []
        result = review._proposals(manager, [
            "Ich trinke grade einen espresso .. magst du das auch ?",
            "ch unterhalte mich grade mit einer bekannten die andrea kaiser heißt",
        ], [], warnings=warnings)
        self.assertEqual([row[5] for row in result], ["Trinkt gerade Espresso"])
        self.assertEqual(len(warnings), 2)

    def test_explicit_hobby_and_current_drink_are_proposed_without_model_inference(self):
        manager = Mock()
        manager.chat_completion.side_effect = ["[]", "[]"]
        result = review._proposals(manager, [
            "Ich trinke grade einen espresso .. magst du das auch ?",
            "ich fahre sehr gerne Achterbahn.",
        ], [])
        self.assertEqual([(row[5], row[6], row[10], row[11]) for row in result], [
            ("Trinkt gerade Espresso", "activity", "current", 1),
            ("Fährt gerne Achterbahn", "hobby", "permanent", None),
        ])
        self.assertEqual(result[0][7], "Ich trinke grade einen espresso")

    def test_long_message_can_yield_more_than_three_grounded_facts(self):
        manager = Mock()
        manager.chat_completion.return_value = json.dumps([
            {"content": "Fährt gerne Achterbahn", "category": "hobby", "temporal": "permanent",
             "ttl_hours": None, "evidence": "Ich fahre gerne Achterbahn"},
            {"content": "Lieblingsachterbahnen sind Taron und Voltron", "category": "preference",
             "temporal": "permanent", "ttl_hours": None,
             "evidence": "Meine Lieblingsachterbahnen sind Taron und Voltron"},
            {"content": "Trinkt gerade Espresso", "category": "activity", "temporal": "current",
             "ttl_hours": 1, "evidence": "Ich trinke gerade Espresso"},
            {"content": "Wohnt in Dinslaken", "category": "location", "temporal": "permanent",
             "ttl_hours": None, "evidence": "Ich wohne in Dinslaken"},
        ])
        message = (
            "Ich fahre gerne Achterbahn. Meine Lieblingsachterbahnen sind Taron und Voltron. "
            "Ich trinke gerade Espresso – magst du den auch? Ich wohne in Dinslaken nahe Duisburg."
        )
        result = review._proposals(manager, [message], [])
        self.assertEqual([row[5] for row in result], [
            "Fährt gerne Achterbahn", "Lieblingsachterbahnen sind Taron und Voltron",
            "Trinkt gerade Espresso", "Wohnt in Dinslaken",
        ])
        self.assertEqual(result[2][11], 1)

    def test_first_person_fact_evidence_must_include_fact_terms(self):
        self.assertFalse(review._is_grounded_user_fact("Mag Tee", "Ich trinke grade einen Espresso."))
        self.assertFalse(review._is_grounded_user_fact("Andrea Kaiser ist 40 Jahre alt", "Ich unterhalte mich mit Andrea Kaiser."))
        self.assertTrue(review._is_grounded_user_fact("Fährt gerne Achterbahn", "Wusstest du, dass ich gerne Achterbahn fahre?"))
        self.assertTrue(review._is_grounded_user_fact("Trinkt gerade Espresso", "Ich trinke grade einen Espresso."))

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
                        "category": "activity", "temporal": "current", "ttl_hours": 1,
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
        self.assertEqual([(r[10], r[11]) for r in result], [("current", 1), ("permanent", None)])
        self.assertEqual(manager.chat_completion.call_count, 5)


if __name__ == "__main__":
    unittest.main()
