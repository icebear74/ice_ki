import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.wikipedia import _title_matches_query
import server


class WikiRelevanceTests(unittest.TestCase):
    def test_search_results_must_match_all_title_terms(self):
        self.assertTrue(_title_matches_query("wer ist Andrea Kaiser", "Andrea Kaiser"))
        self.assertFalse(_title_matches_query("Andrea Kaiser", "Andrea Doria"))
        self.assertFalse(_title_matches_query("Familie", "Georg Friedrich Händel"))

    def test_images_require_exact_article_title(self):
        result = {
            "title": "Andrea Doria",
            "query": "Andrea Kaiser",
            "image_url": "https://example.org/portrait.jpg",
        }
        self.assertIsNone(server._img_src_for_result(result, "Andrea Kaiser"))

    def test_images_are_kept_for_an_exact_article_title(self):
        result = {
            "title": "Andrea Kaiser",
            "query": "Andrea Kaiser",
            "image_url": "https://example.org/portrait.jpg",
        }
        with patch("db.images.fetch_and_cache_url", return_value=None):
            self.assertEqual(
                server._img_src_for_result(result, "wer ist Andrea Kaiser"),
                "https://example.org/portrait.jpg",
            )

    def test_wikipedia_is_not_searched_for_bare_names_or_conversation_fragments(self):
        self.assertFalse(server._is_explicit_topic_question("Andrea Kaiser"))
        self.assertFalse(server._is_explicit_topic_question("Familie"))
        self.assertFalse(server._is_explicit_topic_question(
            "Ich habe mich vertan, meine Bekannte hat vier Brüder"
        ))
        self.assertTrue(server._is_explicit_topic_question("Wer ist Andrea Kaiser?"))
        self.assertTrue(server._is_explicit_topic_question("Wie viele Brüder hat Andrea Kaiser"))
        self.assertTrue(server._is_explicit_topic_question("How many brothers does Andrea Kaiser have"))


if __name__ == "__main__":
    unittest.main()
