import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workers import enrichment
from workers import research


class BackgroundResearchTests(unittest.TestCase):
    def test_related_articles_must_be_real_links_and_search_term_grounded(self):
        manager = Mock()
        manager.chat_completion.side_effect = [
            json.dumps(["Europa-Park", "Erfundener Park"]),
            json.dumps(["Silver Star", "Erfundene Bahn"]),
        ]
        park = {"title": "Europa-Park", "summary": "Park", "links": ["Silver Star"]}
        ride = {"title": "Silver Star", "summary": "Achterbahn", "links": []}
        with patch("tools.wikipedia.research_article", side_effect=[park, ride]) as research, \
             patch.object(enrichment, "_get_or_create_cache_id", side_effect=[10, 11]), \
             patch.object(enrichment, "_link_memory_to_cache", return_value=True) as link, \
             patch.object(enrichment, "_store_chunks_for_result"):
            self.assertTrue(enrichment._enrich_single(manager, 7, "Mein Lieblingspark ist Europa-Park"))
        self.assertEqual([call.args[0] for call in research.call_args_list], ["Europa-Park", "Silver Star"])
        self.assertEqual(link.call_count, 2)

    def test_network_failure_is_not_reported_as_success(self):
        manager = Mock()
        manager.chat_completion.return_value = '["PAVK"]'
        with patch("tools.wikipedia.research_article", side_effect=RuntimeError("network unavailable")):
            with self.assertRaisesRegex(RuntimeError, "network unavailable"):
                enrichment._enrich_single(manager, 7, "Ich habe PAVK")

    def test_invalid_model_output_is_not_marked_successful(self):
        manager = Mock()
        manager.chat_completion.return_value = "Keine Ahnung"
        with self.assertRaises(json.JSONDecodeError):
            enrichment._enrich_single(manager, 7, "Mein Lieblingspark ist Europa-Park")

    def test_selected_links_are_limited_to_actual_wikipedia_links(self):
        manager = Mock()
        manager.chat_completion.return_value = '```json\n["Silver Star", "Falscher Artikel"]\n```'
        self.assertEqual(
            research._choose_links(manager, "Europa-Park", ["Silver Star"], 3),
            ["Silver Star"],
        )

    def test_background_model_load_and_generation_use_cpu(self):
        from cpu_llm import CpuLLMManager
        torch = Mock()
        torch.inference_mode.return_value.__enter__ = Mock()
        torch.inference_mode.return_value.__exit__ = Mock(return_value=False)
        tokenizer = Mock()
        tokenizer.eos_token_id = 1
        inputs = MagicMock()
        inputs.shape = (1, 3)
        inputs.to.return_value = inputs
        tokenizer.apply_chat_template.return_value = inputs
        tokenizer.decode.return_value = " [] "
        model = MagicMock()
        transformers = Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        transformers.AutoModelForCausalLM.from_pretrained.return_value = model
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            manager = CpuLLMManager("test-model", threads=14)
            manager.load()
            self.assertTrue(manager.is_ready("router"))
            self.assertEqual(manager.chat_completion("router", [Mock(role="user", content="test")]), "[]")
        model.to.assert_called_once_with("cpu")
        torch.set_num_threads.assert_called_once_with(14)
        self.assertFalse(tokenizer.apply_chat_template.call_args.kwargs["return_dict"])
        inputs.to.assert_called_once_with("cpu")

    def test_background_model_loads_fp16_and_generates_on_cuda(self):
            from cpu_llm import CpuLLMManager
            torch = Mock()
            torch.float16 = "fp16"
            torch.cuda.is_available.return_value = True
            torch.inference_mode.return_value.__enter__ = Mock()
            torch.inference_mode.return_value.__exit__ = Mock(return_value=False)
            inputs = MagicMock()
            inputs.shape = (1, 3)
            inputs.to.return_value = inputs
            tokenizer = Mock()
            tokenizer.eos_token_id = 1
            tokenizer.apply_chat_template.return_value = inputs
            tokenizer.decode.return_value = " [] "
            model = MagicMock()
            transformers = Mock()
            transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
            transformers.AutoModelForCausalLM.from_pretrained.return_value = model
            with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
                manager = CpuLLMManager("test-model", threads=4, device="cuda:0")
                manager.load()
                self.assertEqual(manager.chat_completion("router", [Mock(role="user", content="test")]), "[]")
            model.to.assert_called_once_with("cuda:0")
            transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
                "test-model", torch_dtype="fp16",
            )
            inputs.to.assert_called_once_with("cuda:0")

    def test_cuda_device_must_be_available(self):
            from cpu_llm import CpuLLMManager
            torch = Mock()
            torch.cuda.is_available.return_value = False
            transformers = Mock()
            with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
                with self.assertRaisesRegex(RuntimeError, "CUDA.*nicht verfügbar"):
                    CpuLLMManager("test-model", device="cuda:0").load()
            transformers.AutoTokenizer.from_pretrained.assert_not_called()

    def test_comprehensive_research_follows_two_link_levels(self):
        manager = Mock()
        manager.is_ready.return_value = True
        manager.chat_completion.side_effect = ['["B"]', '["C"]']
        articles = {
            "A": {"title": "A", "links": ["B"]},
            "B": {"title": "B", "links": ["C"]},
            "C": {"title": "C", "links": []},
        }
        conn = MagicMock()
        with patch.object(research, "_claim_job", return_value=(1, "A", True)), \
             patch.object(research, "get_connection", return_value=conn), \
             patch("tools.wikipedia.research_article", side_effect=lambda title: articles[title]) as lookup, \
             patch("workers.enrichment._get_or_create_cache_id", side_effect=[1, 2, 3]), \
             patch("workers.enrichment._store_chunks_for_result"):
            self.assertTrue(research.run_next_job(manager))
        self.assertEqual([call.args[0] for call in lookup.call_args_list], ["A", "B", "C"])
        self.assertEqual(conn.__enter__.return_value.cursor.return_value.execute.call_args.args[1], ("completed", None, 1))

    def test_wikipedia_redirect_and_http_failure(self):
        from tools.wikipedia import research_article
        client = MagicMock()
        response = client.__enter__.return_value.get.return_value
        response.json.return_value = {"query": {"pages": [{
            "title": "Arterielle Verschlusskrankheit",
            "extract": "Allgemeine Informationen",
            "fullurl": "https://de.wikipedia.org/wiki/Test",
            "links": [{"title": "Blutgefäß"}],
        }]}}
        with patch("tools.wikipedia._get_client", return_value=client):
            article = research_article("PAVK")
            self.assertEqual(article["links"], ["Blutgefäß"])
            self.assertEqual(article["title"], "Arterielle Verschlusskrankheit")
            response.raise_for_status.side_effect = RuntimeError("offline")
            with self.assertRaisesRegex(RuntimeError, "offline"):
                research_article("PAVK")


if __name__ == "__main__":
    unittest.main()
