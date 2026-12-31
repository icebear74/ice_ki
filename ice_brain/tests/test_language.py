import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db.language import parse_language_preference


class LanguagePreferenceTests(unittest.TestCase):
    def test_explicit_preference(self):
        self.assertEqual(parse_language_preference("ich bevorzuge antworten in Deutsch"), "Deutsch")
        self.assertEqual(parse_language_preference("Ich möchte Antworten auf Englisch."), "Englisch")

    def test_other_statements_do_not_change_preference(self):
        for message in (
            "Bevorzugt sie Antworten in Deutsch?",
            "ich bevorzuge antworten in Deutsch, aber nicht immer",
            "ich bevorzuge antworten in " + "a" * 41,
        ):
            with self.subTest(message=message):
                self.assertIsNone(parse_language_preference(message))
