import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db import memory


class MemoryExtractionTests(unittest.TestCase):
    def test_pure_knowledge_question_does_not_create_user_preferences(self):
        manager = Mock()
        with patch.object(memory, "_upsert_fact") as upsert:
            memory.extract_memories_sync("alice", "kennst du die PDC?", manager)
        manager.chat_completion.assert_not_called()
        upsert.assert_not_called()

    def test_puzzle_without_personal_disclosure_is_not_extracted(self):
        manager = Mock()
        puzzle = (
            "In einem System gibt es Regeln. Wenn der Dienst im Wartungsmodus lief, "
            "dann ist das Backup fehlgeschlagen. Heute Morgen stellt ein Admin fest, "
            "dass ein Snapshot gelöscht wurde."
        )
        with patch.object(memory, "_upsert_fact") as upsert:
            memory.extract_memories_sync("alice", puzzle, manager)
        manager.chat_completion.assert_not_called()
        upsert.assert_not_called()

    def test_pasted_memory_export_is_not_extracted_as_user_facts(self):
        manager = Mock()
        export = '<?xml version="1.0"?><table_data><row><field>Ich trinke Espresso</field></row></table_data>'
        with patch.object(memory, "_upsert_fact") as upsert:
            memory.extract_memories_sync("alice", export, manager)
        manager.chat_completion.assert_not_called()
        upsert.assert_not_called()

    def test_nearby_city_is_not_used_as_exact_location(self):
        with patch("tools.geocoding.geocode") as geocode:
            memory._geocode_location_fact("alice", "Das ist in der Nähe von Duisburg.", 7)
        geocode.assert_not_called()

    def test_personal_question_with_self_disclosure_still_extracts(self):
        manager = Mock()
        manager.is_ready.return_value = True
        manager.wait_until_ready.return_value = True
        manager.chat_completion.return_value = json.dumps({"facts": []})
        memory.extract_memories_sync("alice", "Wusstest du, dass ich gern Achterbahn fahre?", manager)
        manager.chat_completion.assert_called_once()

    def test_explicit_coaster_hobby_is_saved_even_when_model_returns_no_facts(self):
        manager = Mock()
        manager.is_ready.return_value = True
        manager.wait_until_ready.return_value = True
        manager.chat_completion.return_value = json.dumps({"facts": []})
        conn = MagicMock()
        models_module = types.ModuleType("models")
        models_module.ChatMessage = lambda role, content: types.SimpleNamespace(role=role, content=content)
        connection_module = types.ModuleType("db.connection")
        connection_module.get_connection = Mock(return_value=conn)
        message = "Ich fahre sehr gerne Achterbahn. Wusstest du das?"

        with patch.dict(sys.modules, {"models": models_module, "db.connection": connection_module}), \
             patch.object(memory, "_upsert_fact", return_value=1) as upsert:
            memory.extract_memories_sync("alice", message, manager)

        fact = upsert.call_args.args[2]
        self.assertEqual(fact["content"], "Fährt gerne Achterbahn")
        self.assertEqual(fact["category"], "hobby")
        self.assertEqual(fact["temporal"], "permanent")
        self.assertIsNone(fact["ttl"])

    def test_explicit_current_espresso_is_saved_as_short_activity(self):
        manager = Mock()
        manager.is_ready.return_value = True
        manager.wait_until_ready.return_value = True
        manager.chat_completion.return_value = json.dumps({"facts": []})
        conn = MagicMock()
        models_module = types.ModuleType("models")
        models_module.ChatMessage = lambda role, content: types.SimpleNamespace(role=role, content=content)
        connection_module = types.ModuleType("db.connection")
        connection_module.get_connection = Mock(return_value=conn)

        with patch.dict(sys.modules, {"models": models_module, "db.connection": connection_module}), \
             patch.object(memory, "_upsert_fact", return_value=1) as upsert:
            memory.extract_memories_sync("alice", "Ich trinke grade einen espresso .. magst du das auch ?", manager)

        fact = upsert.call_args.args[2]
        self.assertEqual(fact["content"], "Trinkt gerade Espresso")
        self.assertEqual(fact["category"], "activity")
        self.assertEqual(fact["temporal"], "current")
        self.assertEqual(fact["ttl"], "1h")

    def test_explicit_coaster_hobby_detection_ignores_hypotheticals(self):
        self.assertEqual(
            memory._explicit_coaster_hobby_facts("Wenn ich Achterbahn fahre, wird mir schlecht."),
            [],
        )
        self.assertEqual(
            memory._explicit_coaster_hobby_facts("Ich fahre nicht gerne Achterbahn."),
            [],
        )

    def test_cpu_retries_bad_mood_and_retains_explicit_favorites(self):
        manager = Mock(compact_memory_extraction=True)
        manager.is_ready.return_value = True
        manager.wait_until_ready.return_value = True
        manager.chat_completion.side_effect = [
            json.dumps({"facts": [{"content": "Wusste du das ich gerne Achterbahn fahre?",
                                   "category": "mood", "temporal": "current", "ttl": "24h"}]}),
            json.dumps({"facts": [{"subject": "user", "content": "Fährt gerne Achterbahn",
                                   "category": "hobby", "temporal": "permanent", "ttl": None}]}),
        ]
        conn = MagicMock()
        message = "wusstest du das ich gerne Achterbahn fahre? Meine Lieblingsachterbahnen sind Taron und Voltron"
        with patch("db.connection.get_connection", return_value=conn), \
             patch.object(memory, "_upsert_fact", return_value=1) as upsert:
            memory.extract_memories_sync("alice", message, manager)
        facts = [call.args[2] for call in upsert.call_args_list]
        self.assertEqual(manager.chat_completion.call_count, 2)
        self.assertEqual([fact["content"] for fact in facts],
                         ["Fährt gerne Achterbahn", "Lieblingsachterbahnen sind Taron und Voltron"])
        self.assertEqual([fact["category"] for fact in facts], ["hobby", "preference"])
        self.assertTrue(all(fact["temporal"] == "permanent" and fact["ttl"] is None for fact in facts))

    def test_shared_topic_does_not_replace_separate_favorites(self):
        cursor = Mock()
        cursor.fetchall.return_value = [(7, "Fährt gerne Achterbahn")]
        self.assertIsNone(memory._find_similar(cursor, "alice", "preference",
                                              "Lieblingsachterbahnen sind Taron und Voltron"))

    def test_favorite_extraction_requires_explicit_positive_first_person_statement(self):
        self.assertEqual(memory._explicit_favorite_facts("Meine Lieblingsbahnen sind Taron und Voltron."),
                         [("Lieblingsbahnen sind Taron und Voltron", "Meine Lieblingsbahnen sind Taron und Voltron")])
        self.assertEqual(memory._explicit_favorite_facts("Ihre Lieblingsbahnen sind Taron und Voltron."), [])
        self.assertEqual(memory._explicit_favorite_facts("Meine Lieblingsbahnen sind nicht Taron."), [])


if __name__ == "__main__":
    unittest.main()
