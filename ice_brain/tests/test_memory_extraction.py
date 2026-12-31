import json
from pathlib import Path
import sys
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
