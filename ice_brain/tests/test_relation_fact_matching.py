import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.relations import _find_similar_relation_fact


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.query = ""

    def execute(self, query, params):
        self.query = query

    def fetchall(self):
        return self.rows


class RelationFactMatchingTests(unittest.TestCase):
    def test_changed_number_replaces_same_fact_not_another_fact_about_person(self):
        cursor = FakeCursor([
            (4, "Andrea Kaiser ist eine deutsche Moderatorin", "Andrea Kaiser"),
            (5, "Andrea Kaiser hat drei Brüder", "Andrea Kaiser"),
        ])

        match = _find_similar_relation_fact(
            cursor, 7, "personal", "Andrea Kaiser hat vier Brüder"
        )

        self.assertEqual(match, 5)
        self.assertIn("WHERE rm.relation_id = %s", cursor.query)
        self.assertNotIn("WHERE rm.relation_id = %s AND rm.category", cursor.query)

    def test_person_name_alone_does_not_match_unrelated_facts(self):
        cursor = FakeCursor([
            (4, "Andrea Kaiser ist eine deutsche Moderatorin", "Andrea Kaiser"),
        ])

        match = _find_similar_relation_fact(
            cursor, 7, "personal", "Andrea Kaiser hat drei Brüder"
        )

        self.assertIsNone(match)


if __name__ == "__main__":
    unittest.main()
