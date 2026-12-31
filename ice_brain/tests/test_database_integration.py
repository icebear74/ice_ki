"""Opt-in integration test against a disposable, precreated MariaDB database."""

import json
import os
from pathlib import Path
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server


class FakeModel(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(data)
        self.send_response(200)
        self.end_headers()
        system = data["messages"][0]["content"]
        if data["stream"]:
            self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"Pruefung"}}]}\n\n')
            content = "[WEB_SEARCH: Beispiel]" if "Werkzeugtest" in data["messages"][-1]["content"] else "Antwort"
            for part in (content[:6], content[6:]):
                event = {"choices": [{"delta": {"content": part}}]}
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            if "Abbruchtest" not in data["messages"][-1]["content"]:
                self.wfile.write(b'data: [DONE]\n\n')
            return
        if "intent classifier" in system:
            question = data["messages"][-1]["content"]
            intent = "web_search" if "aktuell" in question else "general"
            content = json.dumps({"intent": intent, "confidence": 0.99, "entities": {"topic": "Test"}})
        elif "memory extraction assistant" in system:
            content = json.dumps({"facts": [{"subject": "user", "category": "preference", "content": "Mag grünen Tee"}]})
        else:
            content = "Antwort"
        self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


@unittest.skipUnless(os.environ.get("ICE_TEST_MYSQL_SOCKET"), "requires disposable MariaDB socket")
class DatabaseIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        cls.thread = threading.Thread(target=cls.model.serve_forever, daemon=True)
        cls.thread.start()
        cls.addClassCleanup(cls.model.server_close)
        cls.addClassCleanup(cls.model.shutdown)
        cfg = types.ModuleType("config")
        cfg.MODELS = {}
        cfg.MYSQL = {
            "unix_socket": os.environ["ICE_TEST_MYSQL_SOCKET"],
            "user": os.environ.get("ICE_TEST_DB_USER", "root"),
            "password": os.environ.get("ICE_TEST_DB_PASSWORD", ""),
            "database": "ice_brain_test", "pool_size": 5,
        }
        cfg.ADMIN_USER = "admin"
        cfg.EMBEDDING_MODEL = {"gpu": None}
        cls.patchers = [
            patch.dict(sys.modules, {"config": cfg}),
            patch.dict(os.environ, {
                "ICE_DB_PRECREATED": "1", "ICE_REQUIRE_AUTH": "1",
                "ICE_ADMIN_PASSWORD": "initial-test-password",
                "ICE_REMOTE_LLM_URL": f"http://127.0.0.1:{cls.model.server_port}",
                "ICE_SYSTEM_PROMPT": "Bitte antworte auf Deutsch.",
            }),
            patch("tools.embeddings.load_embedding_model", return_value=True),
            patch("tools.embeddings.embed_one", return_value=np.full(768, 1 / np.sqrt(768), dtype=np.float32)),
            patch.object(server, "_live_wiki_context_proactive", return_value=""),
            patch.object(server, "_web_search_context", return_value="TEST-QUELLE https://example.com"),
        ]
        for p in cls.patchers:
            p.start()
            cls.addClassCleanup(p.stop)
        cls.client = TestClient(server.app)
        cls.client.__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def test_accounts_memory_research_and_streaming(self):
        from db.connection import get_connection
        from db.memory import extract_memories_sync, semantic_recall

        self.assertEqual(self.client.get("/ready").status_code, 200)
        admin = self.client.post("/auth/login", json={"username": "admin", "password": "initial-test-password"})
        self.assertEqual(admin.status_code, 200, admin.text)
        admin_token = admin.json()["token"]
        tokens = {}
        passwords = {}
        for username in ("alice", "bob"):
            created = self.client.post("/auth/create-user", json={"username": username, "session_token": admin_token})
            self.assertEqual(created.status_code, 200, created.text)
            passwords[username] = created.json()["password"]
            login = self.client.post("/auth/login", json={"username": username, "password": created.json()["password"]})
            self.assertEqual(login.status_code, 200, login.text)
            tokens[username] = login.json()["token"]

        extract_memories_sync("alice", "Ich mag Tee", server.llm_manager)
        self.assertTrue(any(row["content"] == "Mag grünen Tee" for row in semantic_recall("alice", "Tee")))
        self.assertFalse(any(row["content"] == "Mag grünen Tee" for row in semantic_recall("bob", "Tee")))

        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM user_memory WHERE user_id = 'alice' AND content = 'Mag grünen Tee'")
            memory_id = cursor.fetchone()[0]
            cursor.execute("INSERT INTO user_memory (user_id, category, content, is_core) VALUES ('alice', 'preference', 'ALICE-FACT', TRUE), ('bob', 'preference', 'BOB-FACT', TRUE)")
            conn.commit()
            cursor.close()

        from db.memory import load_memories_for_prompt, _upsert_fact
        from workers.enrichment import _enrich_single
        manager = types.SimpleNamespace(chat_completion=lambda **kwargs: '["Tee"]' if "Fact:" in kwargs["messages"][0].content else "[]")
        article = {"title": "Tee", "summary": "Allgemeines Wissen über Tee", "full_text": "Tee", "source_url": "https://de.wikipedia.org/wiki/Tee", "links": []}
        with patch("tools.wikipedia.research_article", return_value=article), \
             patch("workers.enrichment._store_chunks_for_result"):
            self.assertTrue(_enrich_single(manager, memory_id, "Mag grünen Tee"))
        recalled = [{"id": memory_id, "source": "user_memory", "content": "Mag grünen Tee", "category": "preference"}]
        with patch("db.memory.semantic_recall", return_value=recalled):
            self.assertIn("Allgemeines Wissen über Tee", load_memories_for_prompt("alice", "Tee"))
            self.assertNotIn("Allgemeines Wissen über Tee", load_memories_for_prompt("bob", "Tee"))
        command = {
            "session_token": tokens["alice"],
            "messages": [{"role": "user", "content": "informiere dich umfassend über Tee"}],
            "stream": True,
        }
        response = self.client.post("/v1/chat/completions", json=command)
        self.assertIn("vorgemerkt", response.json()["choices"][0]["message"]["content"])
        from workers.research import run_next_job
        job_manager = types.SimpleNamespace(is_ready=lambda role: True, chat_completion=lambda *args, **kwargs: "[]")
        with patch("tools.wikipedia.research_article", return_value=article), \
             patch("workers.enrichment._store_chunks_for_result"):
            self.assertTrue(run_next_job(job_manager))
        command["messages"] = [{"role": "user", "content": "Statistik"}]
        self.assertIn("Tee: fertig", self.client.post("/v1/chat/completions", json=command).json()["choices"][0]["message"]["content"])
        command["session_token"] = tokens["bob"]
        self.assertNotIn("Tee: fertig", self.client.post("/v1/chat/completions", json=command).json()["choices"][0]["message"]["content"])
        from db.research import context_for_message
        self.assertIn("Allgemeines Wissen über Tee", context_for_message("alice", "Erzähl mir von Tee"))
        self.assertEqual("", context_for_message("bob", "Erzähl mir von Tee"))
        from tools.wikipedia import wiki_live_lookup_by_title
        summary = {"title": "Tee", "extract": "Aktualisierter Tee-Artikel", "content_urls": {"desktop": {"page": article["source_url"]}}}
        with patch("tools.wikipedia._api_summary", return_value=summary), \
             patch("tools.wikipedia._api_full_text", return_value="Aktualisierter Tee-Artikel"), \
             patch("db.wiki.refresh_article_chunks"):
            wiki_live_lookup_by_title("Tee")
        self.assertIn("Aktualisierter Tee-Artikel", context_for_message("alice", "Tee"))
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE user_memory SET enriched = TRUE WHERE id = %s", (memory_id,))
            _upsert_fact(cursor, "alice", {"content": "Mag grünen Tee ohne Zucker", "category": "preference", "importance": 0.6, "ttl": None})
            cursor.execute("SELECT enriched FROM user_memory WHERE id = %s", (memory_id,))
            self.assertFalse(cursor.fetchone()[0])
            cursor.execute("SELECT COUNT(*) FROM memory_knowledge_link WHERE memory_id = %s", (memory_id,))
            self.assertEqual(cursor.fetchone()[0], 0)
            conn.commit()
            cursor.close()

        payload = {
            "user": "bob", "session_token": tokens["alice"],
            "messages": [{"role": "user", "content": "Hallo"}],
            "stream": True, "thinking": True,
        }
        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("reasoning_content", response.text)
        self.assertIn("[DONE]", response.text)
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: {")]
        self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in events), "Antwort")
        request = next(r for r in reversed(FakeModel.requests) if r["stream"])
        self.assertTrue(request["chat_template_kwargs"]["enable_thinking"])
        self.assertIn("ALICE-FACT", request["messages"][0]["content"])
        self.assertNotIn("BOB-FACT", request["messages"][0]["content"])
        self.assertIn("Bitte antworte auf Deutsch", request["messages"][0]["content"])

        payload["thinking"] = False
        payload["messages"] = [{"role": "user", "content": "Was ist aktuell?"}]
        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        request = next(r for r in reversed(FakeModel.requests) if r["stream"])
        self.assertFalse(request["chat_template_kwargs"]["enable_thinking"])
        self.assertIn("TEST-QUELLE", request["messages"][0]["content"])

        payload["messages"] = [{"role": "user", "content": "Werkzeugtest"}]
        with patch.object(server, "_execute_tool_calls", return_value="Werkzeug-Ergebnis") as execute:
            response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("[DONE]", response.text)
        self.assertNotIn("WEB_SEARCH", response.text)
        execute.assert_called_once_with([("WEB_SEARCH", "Beispiel")], "alice")
        rerun = next(r for r in reversed(FakeModel.requests) if not r["stream"] and
                     "Werkzeug-Ergebnis" in r["messages"][-1]["content"])
        self.assertFalse(rerun["chat_template_kwargs"]["enable_thinking"])

        payload["messages"] = [{"role": "user", "content": "Abbruchtest"}]
        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertIn('"error"', response.text)
        self.assertNotIn("[DONE]", response.text)

        rejected = self.client.post("/auth/change-password", json={
            "session_token": tokens["alice"],
            "current_password": "incorrect",
            "new_password": "different-test-password",
        })
        self.assertEqual(rejected.status_code, 403, rejected.text)
        self.assertEqual(server._resolve_token(tokens["alice"]), "alice")
        changed = self.client.post("/auth/change-password", json={
            "session_token": tokens["alice"],
            "current_password": passwords["alice"],
            "new_password": "different-test-password",
        })
        self.assertEqual(changed.status_code, 200, changed.text)
        self.assertIsNone(server._resolve_token(tokens["alice"]))
        self.assertEqual(self.client.post("/auth/login", json={
            "username": "alice", "password": "different-test-password"
        }).status_code, 200)

        self.client.cookies.clear()
        self.assertEqual(self.client.get("/api/image/1").status_code, 401)


if __name__ == "__main__":
    unittest.main()
