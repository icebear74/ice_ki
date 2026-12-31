"""Opt-in integration test against a disposable, precreated MariaDB database."""

import json
import os
from pathlib import Path
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, call, patch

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
            intent = "web_search" if "aktuell" in question or "kennst du die pdc" in question.lower() else "general"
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
                "ICE_ADMIN_PASSWORD": "adminpw8",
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

    def test_selective_memory_and_wiki_management(self):
        from db.connection import get_connection
        from db.users import create_user

        user_id = create_user("knowledge-manager")
        other_id = create_user("knowledge-other")
        token = server._new_token(user_id)
        admin_token = server._new_token("admin")
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content) VALUES (%s, 'hobby', 'Testhobby')",
                (user_id,),
            )
            memory_id = cursor.lastrowid
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content) VALUES (%s, 'personal', 'Privat')",
                (other_id,),
            )
            other_memory = cursor.lastrowid
            cursor.execute("INSERT INTO wiki_cache (title, query, summary) VALUES ('Managementtest', 'Test', 'Wissen')")
            cache_id = cursor.lastrowid
            cursor.execute(
                "INSERT INTO memory_knowledge_link (memory_id, cache_id) VALUES (%s, %s), (%s, %s)",
                (memory_id, cache_id, other_memory, cache_id),
            )
            cursor.execute(
                "INSERT INTO wiki_chunks (article_id, title, chunk_idx, content) VALUES (%s, 'Managementtest', 0, 'Abschnitt')",
                (cache_id,),
            )
            cursor.execute("INSERT INTO relations (user_id, name, relation_type) VALUES (%s, 'Testperson', 'friend')", (user_id,))
            relation_id = cursor.lastrowid
            cursor.execute("INSERT INTO relation_memory (relation_id, category, content) VALUES (%s, 'hobby', 'Testfakt')", (relation_id,))
            relation_memory_id = cursor.lastrowid
            cursor.execute("INSERT INTO relation_knowledge_link (memory_id, cache_id) VALUES (%s, %s)", (relation_memory_id, cache_id))
            conn.commit()
            cursor.close()
        params = {"session_token": token}
        entries = self.client.get("/v1/knowledge", params=params).json()["entries"]
        self.assertEqual([entry["id"] for entry in entries], [memory_id])
        self.assertEqual(self.client.delete(
            f"/v1/knowledge/memory/{other_memory}", params=params,
        ).status_code, 404)
        self.assertEqual(self.client.delete(
            f"/v1/knowledge/wiki/{cache_id}", params=params,
        ).status_code, 403)
        self.assertEqual(self.client.get(
            f"/v1/knowledge/memory/{memory_id}/links", params=params,
        ).json()["entries"][0]["id"], cache_id)
        self.assertEqual(self.client.delete(
            f"/v1/knowledge/memory/{memory_id}",
            params={**params, "links_only": "true", "cache_id": cache_id},
        ).status_code, 200)
        self.assertEqual(self.client.get(
            f"/v1/knowledge/memory/{memory_id}/links", params=params,
        ).json()["entries"], [])
        self.assertEqual(self.client.delete(
            f"/v1/knowledge/memory/{memory_id}",
            params={**params, "links_only": "true", "cache_id": cache_id},
        ).status_code, 404)
        self.assertEqual(self.client.delete(
            f"/v1/knowledge/relation-memory/{relation_memory_id}", params=params,
        ).status_code, 200)
        self.assertEqual(self.client.delete(f"/v1/memory/{memory_id}", params=params).status_code, 200)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM wiki_cache WHERE id = %s", (cache_id,))
            self.assertEqual(cursor.fetchone()[0], 1)
            cursor.execute("SELECT COUNT(*) FROM memory_knowledge_link WHERE memory_id = %s", (other_memory,))
            self.assertEqual(cursor.fetchone()[0], 1)
            cursor.close()
        self.assertEqual(self.client.delete(
            f"/v1/knowledge/wiki/{cache_id}", params={"session_token": admin_token},
        ).status_code, 200)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM wiki_chunks WHERE article_id = %s", (cache_id,))
            self.assertEqual(cursor.fetchone()[0], 0)
            cursor.close()

    def test_review_loads_older_memories_and_their_links(self):
        from db.connection import get_connection
        from db.users import create_user
        from workers.review import _load_inputs

        user_id = create_user("old-review")
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, created_at, updated_at) "
                "VALUES (%s, 'hobby', 'Falscher alter Fakt', DATE_SUB(NOW(), INTERVAL 10 DAY), DATE_SUB(NOW(), INTERVAL 10 DAY))",
                (user_id,),
            )
            memory_id = cursor.lastrowid
            cursor.execute("INSERT INTO wiki_cache (title, query, summary) VALUES ('Alter Reviewartikel', 'Test', 'Altes Wissen')")
            cache_id = cursor.lastrowid
            cursor.execute("INSERT INTO memory_knowledge_link (memory_id, cache_id) VALUES (%s, %s)", (memory_id, cache_id))
            cursor.execute("INSERT INTO conversation_log (user_id, role, content) VALUES (%s, 'user', 'Das habe ich nie gesagt')", (user_id,))
            cursor.execute("SELECT DATE_SUB(NOW(), INTERVAL 2 DAY), NOW()")
            cutoff, end_at = cursor.fetchone()
            conn.commit()
            cursor.close()
        _, memories, links = _load_inputs(user_id, cutoff, end_at)
        self.assertEqual(memories[0][1], memory_id)
        self.assertEqual(links[0][4], cache_id)

    def test_weather_question_uses_residence_without_invented_router_topic(self):
        token = server._new_token("admin")
        with patch("tools.weather.get_weather_for_user", return_value="Wetter-Testdaten") as weather:
            result = self.client.post("/v1/chat/completions", json={
                "session_token": token,
                "messages": [{"role": "user", "content": "Wie ist das Wetter heute?"}],
            })
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["router_intent"], "weather")
        weather.assert_called_once_with("admin", None)

    def test_legacy_residence_is_geocoded_instead_of_nearby_city(self):
        from db.connection import get_connection
        from db.users import create_user
        from tools.location import get_active_location

        user_id = create_user("legacy-location")
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content) VALUES "
                "(%s, 'preference', 'Ich wohne in Dinslaken.'), "
                "(%s, 'location', 'In der Nähe von Duisburg (📍 51.4350, 6.7596)')",
                (user_id, user_id),
            )
            conn.commit()
            cursor.close()
        with patch("tools.geocoding.geocode", return_value={
            "lat": 51.5672, "lon": 6.7331, "display_name": "Dinslaken, Nordrhein-Westfalen",
        }) as geocode:
            location = get_active_location(user_id)
        geocode.assert_called_once_with("Dinslaken")
        self.assertAlmostEqual(location["latitude"], 51.5672)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT category, latitude FROM user_memory WHERE user_id = %s AND content LIKE 'Ich wohne%%'", (user_id,))
            category, latitude = cursor.fetchone()
            self.assertEqual(category, "location")
            self.assertAlmostEqual(float(latitude), 51.5672)
            cursor.close()

    def test_accounts_memory_research_and_streaming(self):
        from db.connection import get_connection
        from db.memory import extract_memories_sync, semantic_recall

        self.assertEqual(self.client.get("/ready").status_code, 200)
        admin = self.client.post("/auth/login", json={"username": "admin", "password": "adminpw8"})
        self.assertEqual(admin.status_code, 200, admin.text)
        admin_token = admin.json()["token"]
        tokens = {}
        passwords = {}
        for username in ("alice", "bob"):
            created = self.client.post("/auth/create-user", json={"username": username, "session_token": admin_token})
            self.assertEqual(created.status_code, 200, created.text)
            passwords[username] = created.json()["password"]
            self.assertRegex(passwords[username], r"^[abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789]{12}$")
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
        too_short = self.client.post("/auth/change-password", json={
            "session_token": tokens["alice"],
            "current_password": passwords["alice"],
            "new_password": "1234567",
        })
        self.assertEqual(too_short.status_code, 422, too_short.text)
        self.assertEqual(server._resolve_token(tokens["alice"]), "alice")
        changed = self.client.post("/auth/change-password", json={
            "session_token": tokens["alice"],
            "current_password": passwords["alice"],
            "new_password": "newpass8",
        })
        self.assertEqual(changed.status_code, 200, changed.text)
        self.assertIsNone(server._resolve_token(tokens["alice"]))
        self.assertEqual(self.client.post("/auth/login", json={
            "username": "alice", "password": "newpass8"
        }).status_code, 200)

        self.client.cookies.clear()
        self.assertEqual(self.client.get("/api/image/1").status_code, 401)

    def test_review_preview_confirmation_and_user_isolation(self):
        from db.connection import get_connection
        from workers.review import run_next_review

        admin = self.client.post("/auth/login", json={"username": "admin", "password": "adminpw8"}).json()["token"]
        created = self.client.post("/auth/create-user", json={"username": "reviewer", "session_token": admin}).json()
        token = self.client.post("/auth/login", json={"username": "reviewer", "password": created["password"]}).json()["token"]
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversation_log (user_id, role, content) VALUES "
                "('reviewer', 'user', 'Ich mag Kräutertee und ich mag Achterbahnen, aber ich mag keinen Kaffee. Ich trinke gerade einen Espresso')"
            )
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, temporal, expires_at) VALUES "
                "('reviewer', 'mood', 'Mag Tee', 'current', DATE_ADD(NOW(), INTERVAL 1 DAY))"
            )
            memory_id = cursor.lastrowid
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, temporal, expires_at) VALUES "
                "('reviewer', 'activity', 'Trinkt gerade Espresso', 'current', DATE_SUB(NOW(), INTERVAL 1 DAY))"
            )
            espresso_id = cursor.lastrowid
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, is_core) "
                "VALUES ('reviewer', 'personal', 'Geschützte Erinnerung', TRUE)"
            )
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content) VALUES ('reviewer', 'timezone', 'Europe/Berlin')"
            )
            cursor.execute("INSERT INTO wiki_cache (title, query, summary) VALUES ('Reviewquelle', 'Reviewquelle', 'Quelle')")
            cache_id = cursor.lastrowid
            cursor.execute("INSERT INTO memory_knowledge_link (memory_id, cache_id) VALUES (%s, %s)", (memory_id, cache_id))
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content) VALUES ('reviewer', 'hobby', 'Mag Züge')"
            )
            train_id = cursor.lastrowid
            cursor.execute("INSERT INTO wiki_cache (title, query, summary) VALUES ('Unpassend', 'Unpassend', 'Anderes Thema')")
            unrelated_id = cursor.lastrowid
            cursor.execute("INSERT INTO memory_knowledge_link (memory_id, cache_id) VALUES (%s, %s)", (train_id, unrelated_id))
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content) VALUES ('reviewer', 'preference', 'Mag Kaffee')"
            )
            conn.commit()
            cursor.close()

        payload = {"session_token": token, "messages": [{"role": "user", "content": "analysiere die letzten 2 tage neu"}]}
        with patch.dict(os.environ, {"ICE_CPU_MODEL": "test-cpu-model"}):
            result = self.client.post("/v1/chat/completions", json=payload)
        self.assertIn("Neuanalyse #", result.json()["choices"][0]["message"]["content"])
        manager = types.SimpleNamespace(is_ready=lambda role: True)
        outputs = [
            {"action": "replace", "proposed": "Mag Kräutertee", "category": "preference", "temporal": "permanent", "ttl_hours": None, "reason": "Präzisierung", "evidence": "Ich mag Kräutertee"},
            {"action": "replace", "proposed": "Trinkt gerade Espresso", "category": "activity", "temporal": "current", "ttl_hours": 8, "reason": "Aktuelle Handlung", "evidence": "Ich trinke gerade einen Espresso"},
            {"action": "keep"},
            {"action": "delete", "temporal": "past", "ttl_hours": None, "reason": "Widersprochen", "evidence": "ich mag keinen Kaffee"},
            {"action": "unlink", "reason": "Nicht zum Hobby passend"},
            [{"content": "Mag Achterbahnen", "category": "hobby", "temporal": "permanent", "ttl_hours": None, "evidence": "ich mag Achterbahnen"}],
        ]
        with patch("workers.review._json_response", side_effect=outputs) as review_response:
            self.assertTrue(run_next_review(manager))
        self.assertIn("Ablaufdatum:", review_response.call_args_list[1].args[1])
        payload["messages"] = [{"role": "user", "content": "Analyse Status"}]
        preview = self.client.post("/v1/chat/completions", json=payload).json()["choices"][0]["message"]["content"]
        self.assertIn("Mag Kräutertee", preview)
        self.assertIn("preference; permanent; ohne Ablaufdatum", preview)
        self.assertIn("activity; current; läuft in 8 Stunden ab", preview)
        self.assertIn("Mag Achterbahnen", preview)
        self.assertIn("hobby; permanent; ohne Ablaufdatum", preview)
        self.assertIn("Verknüpfung entfernen", preview)
        self.assertIn("Unpassend", preview)
        self.assertIn("Analyse anwenden", preview)
        from db.review import get_review, apply_review
        job = get_review("reviewer")
        candidates = job[-1]
        link_candidate = next(c[-1] for c in candidates if c[0] == "unlink")
        memory_candidate = next(c[-1] for c in candidates if c[2] == memory_id and c[0] == "replace")
        delete_candidate = next(c[-1] for c in candidates if c[0] == "delete")
        self.assertIsNone(get_review("admin", job[0]))
        with self.assertRaises(ValueError):
            apply_review("admin", job[0], memory_candidate)
        with self.assertRaisesRegex(ValueError, "einzelnen Vorschlag"):
            apply_review("reviewer", job[0])
        with self.assertRaisesRegex(ValueError, "nur zur Prüfung"):
            apply_review("reviewer", job[0], delete_candidate)
        review_api = self.client.get(f"/v1/reviews/{job[0]}", params={"session_token": token})
        self.assertEqual(review_api.status_code, 200)
        self.assertEqual(review_api.json()["id"], job[0])
        self.assertEqual(len(review_api.json()["candidates"]), len(candidates))
        self.assertEqual(
            self.client.get(f"/v1/reviews/{job[0]}", params={"session_token": server._new_token("admin")}).status_code,
            404,
        )
        self.assertEqual(self.client.get(
            "/v1/reviews/latest", params={"session_token": "invalid"},
        ).status_code, 401)
        discarded = self.client.delete(
            f"/v1/reviews/{job[0]}/candidates/{delete_candidate}", params={"session_token": token},
        )
        self.assertEqual(discarded.status_code, 200, discarded.text)
        self.assertEqual(self.client.delete(
            f"/v1/reviews/{job[0]}/candidates/{delete_candidate}", params={"session_token": token},
        ).status_code, 404)

        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE wiki_cache SET summary = 'Geändert' WHERE id = %s", (unrelated_id,))
            conn.commit()
            cursor.close()
        with self.assertRaisesRegex(ValueError, "Recherche-Verknüpfung"):
            apply_review("reviewer", job[0], link_candidate)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE wiki_cache SET summary = 'Anderes Thema' WHERE id = %s", (unrelated_id,))
            conn.commit()
            cursor.close()
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE user_memory SET content = 'Geändert' WHERE id = %s", (memory_id,))
            conn.commit()
            cursor.close()
        with self.assertRaisesRegex(ValueError, "inzwischen geändert"):
            apply_review("reviewer", job[0], memory_candidate)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM user_memory WHERE user_id = 'reviewer' AND content = 'Mag Achterbahnen'")
            self.assertEqual(cursor.fetchone()[0], 0)
            cursor.execute("UPDATE user_memory SET content = 'Mag Tee' WHERE id = %s", (memory_id,))
            cursor.execute("UPDATE review_candidates c JOIN user_memory m ON m.id = c.memory_id SET c.memory_updated_at = m.updated_at WHERE c.job_id = %s", (job[0],))
            conn.commit()
            cursor.close()
        add_candidate = next(c[-1] for c in candidates if c[0] == "add")
        applied_via_api = self.client.post(
            f"/v1/reviews/{job[0]}/candidates/{add_candidate}/apply", params={"session_token": token},
        )
        self.assertEqual(applied_via_api.status_code, 200, applied_via_api.text)
        self.assertEqual(applied_via_api.json()["applied"], 1)
        for candidate in candidates:
            if candidate[0] == "delete" or candidate[-1] == add_candidate:
                continue
            payload["messages"] = [{"role": "user", "content": f"Analyse anwenden {job[0]} {candidate[-1]}"}]
            self.assertIn("1 Vorschlag übernommen", self.client.post("/v1/chat/completions", json=payload).json()["choices"][0]["message"]["content"])
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT content FROM user_memory WHERE user_id = 'reviewer' ORDER BY content")
            self.assertEqual([row[0] for row in cursor.fetchall()], ["Europe/Berlin", "Geschützte Erinnerung", "Mag Achterbahnen", "Mag Kaffee", "Mag Kräutertee", "Mag Züge", "Trinkt gerade Espresso"])
            cursor.execute("SELECT COUNT(*) FROM conversation_log WHERE user_id = 'reviewer'")
            self.assertEqual(cursor.fetchone()[0], 1)
            cursor.execute("SELECT COUNT(*) FROM memory_knowledge_link WHERE memory_id = %s", (memory_id,))
            self.assertEqual(cursor.fetchone()[0], 0)
            cursor.execute("SELECT COUNT(*) FROM wiki_cache WHERE id = %s", (cache_id,))
            self.assertEqual(cursor.fetchone()[0], 1)
            cursor.execute("SELECT COUNT(*) FROM memory_knowledge_link WHERE memory_id = %s", (train_id,))
            self.assertEqual(cursor.fetchone()[0], 0)
            cursor.execute("SELECT COUNT(*) FROM wiki_cache WHERE id = %s", (unrelated_id,))
            self.assertEqual(cursor.fetchone()[0], 1)
            cursor.execute("SELECT category, temporal, expires_at FROM user_memory WHERE id = %s", (memory_id,))
            self.assertEqual(cursor.fetchone(), ("preference", "permanent", None))
            cursor.execute("SELECT category, temporal, expires_at FROM user_memory WHERE id = %s", (espresso_id,))
            espresso = cursor.fetchone()
            self.assertEqual(espresso[:2], ("activity", "current"))
            self.assertIsNotNone(espresso[2])
            cursor.close()

    def test_review_can_use_the_main_model_on_request(self):
        from db.connection import get_connection
        from db.review import create_review, get_review
        from workers.review import run_next_review

        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversation_log (user_id, role, content) "
                "VALUES ('main-reviewer', 'user', 'Ich fahre gerne Achterbahn')"
            )
            conn.commit()
            cursor.close()
        job_id = create_review("main-reviewer", 2, "main")
        cpu_manager = types.SimpleNamespace(is_ready=lambda role: True)
        main_manager = types.SimpleNamespace(is_ready=lambda role: True)
        with patch("workers.review._json_response", return_value=[]) as response:
            self.assertTrue(run_next_review(cpu_manager, main_manager))
        self.assertIs(response.call_args.args[0], main_manager)
        job = get_review("main-reviewer", job_id)
        self.assertEqual((job[2], job[5]), ("completed", "main"))

    def test_full_memory_rebuild_reads_all_history_and_only_stages_new_facts(self):
        from db.connection import get_connection
        from db.review import apply_review, get_review
        from db.users import create_user
        from workers.review import run_next_review

        user_id = create_user("rebuild-reviewer")
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversation_log (user_id, role, content) VALUES "
                "(%s, 'user', 'Ich nutze einen ESP32 mit PSRAM.'), "
                "(%s, 'assistant', 'Notiert.'), "
                "(%s, 'user', 'Ich wohne in Dinslaken.')",
                (user_id, user_id, user_id),
            )
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, temporal) "
                "VALUES (%s, 'location', 'Wohnt in Dinslaken', 'permanent')",
                (user_id,),
            )
            location_id = cursor.lastrowid
            conn.commit()
            cursor.close()

        token = server._new_token(user_id)
        with patch.object(server.background_llm_manager, "is_ready", return_value=True), \
             patch.dict(os.environ, {"ICE_CPU_MODEL": "test-cpu-model"}):
            response = self.client.post("/v1/chat/completions", json={
                "session_token": token,
                "messages": [{"role": "user", "content":
                    "Analysiere komplett neu um das Gedächtnis neu aufzubauen mit sichtbarem Fortschritt"}],
            })
        reply = response.json()["choices"][0]["message"]["content"]
        self.assertIn("alle gespeicherten nutzernachrichten", reply.casefold())
        job_id = int(reply.split("#", 1)[1].split()[0])
        manager = types.SimpleNamespace(is_ready=lambda role: True)
        outputs = [
            [{"content": "Nutzt einen ESP32 mit PSRAM", "category": "personal",
              "temporal": "permanent", "ttl_hours": None,
              "evidence": "Ich nutze einen ESP32 mit PSRAM"}],
            [{"content": "Wohnt in Dinslaken", "category": "location",
              "temporal": "permanent", "ttl_hours": None,
              "evidence": "Ich wohne in Dinslaken"}],
        ]
        with patch("workers.review._json_response", side_effect=outputs):
            self.assertTrue(run_next_review(manager))

        review = get_review(user_id, job_id)
        self.assertEqual((review[2], review[7]), ("completed", "rebuild"))
        self.assertEqual((review[8], review[9]), (True, 2))
        self.assertEqual(review[-1][0][0:2], ("add", "user_memory"))
        candidate_id = review[-1][0][-1]
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE review_jobs SET status = 'running', checked_count = 1 WHERE id = %s",
                (job_id,),
            )
            conn.commit()
            cursor.close()
        progress = self.client.post("/v1/chat/completions", json={
            "session_token": token,
            "messages": [{"role": "user", "content": f"Analyse Status {job_id}"}],
        }).json()["choices"][0]["message"]["content"]
        self.assertIn("Fortschritt: 1 von 2 Nachrichten", progress)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE review_jobs SET status = 'completed', checked_count = 2 WHERE id = %s",
                (job_id,),
            )
            conn.commit()
            cursor.close()
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM user_memory WHERE id = %s", (location_id,))
            self.assertEqual(cursor.fetchone()[0], 1)
            cursor.close()
        self.assertEqual(apply_review(user_id, job_id, candidate_id), 1)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT category, content FROM user_memory WHERE user_id = %s ORDER BY id",
                (user_id,),
            )
            self.assertEqual(cursor.fetchall(), [
                ("location", "Wohnt in Dinslaken"),
                ("personal", "Nutzt einen ESP32 mit PSRAM"),
            ])
            cursor.close()

    def test_review_moves_a_named_third_party_fact_to_relation_memory(self):
        from db.connection import get_connection
        from db.review import apply_review, create_review, get_review
        from db.users import create_user
        from workers.review import run_next_review

        user_id = create_user("relation-reviewer")
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversation_log (user_id, role, content) VALUES "
                "(%s, 'user', 'Andrea Kaiser hat sogar 3 Brüder'), "
                "(%s, 'user', 'Ich habe mich vertan, meine Bekannte hat 4 Brüder')",
                (user_id, user_id),
            )
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, temporal) "
                "VALUES (%s, 'relationship', 'Andrea Kaiser hat sogar 3 Brüder', 'permanent')",
                (user_id,),
            )
            conn.commit()
            cursor.close()
        job_id = create_review(user_id, 2)
        manager = types.SimpleNamespace(is_ready=lambda role: True)
        outputs = [
            {
                "action": "move_to_relation", "proposed": "Andrea Kaiser hat 4 Brüder",
                "category": "relationship", "temporal": "permanent", "ttl_hours": None,
                "relation_name": "Andrea Kaiser", "relation_type": "acquaintance",
                "reason": "Die Nutzerin korrigiert die Anzahl.", "evidence": "meine Bekannte hat 4 Brüder",
            },
            [],
        ]
        with patch("workers.review._json_response", side_effect=outputs):
            self.assertTrue(run_next_review(manager))
        preview = get_review(user_id, job_id)
        self.assertEqual(preview[-1][0][0], "move_to_relation")
        self.assertEqual(apply_review(user_id, job_id, preview[-1][0][-1]), 1)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM user_memory WHERE user_id = %s AND content LIKE '%Brüder'", (user_id,))
            self.assertEqual(cursor.fetchone()[0], 0)
            cursor.execute(
                "SELECT rm.content FROM relation_memory rm JOIN relations r ON r.id = rm.relation_id "
                "WHERE r.user_id = %s AND r.name = 'Andrea Kaiser'",
                (user_id,),
            )
            self.assertEqual(cursor.fetchall(), [("Andrea Kaiser hat 4 Brüder",)])
            cursor.close()

    def test_confirmed_location_correction_is_geocoded_from_the_exact_city(self):
        from db.connection import get_connection
        from db.review import apply_review, create_review
        from db.users import create_user

        user_id = create_user("location-reviewer")
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, temporal) "
                "VALUES (%s, 'location', 'Das ist in der Nähe von Duisburg. (📍 51.4350, 6.7596)', 'permanent')",
                (user_id,),
            )
            memory_id = cursor.lastrowid
            cursor.execute("SELECT updated_at FROM user_memory WHERE id = %s", (memory_id,))
            updated_at = cursor.fetchone()[0]
            conn.commit()
            cursor.close()
        job_id = create_review(user_id, 2)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE review_jobs SET status = 'completed' WHERE id = %s", (job_id,))
            cursor.execute(
                "INSERT INTO review_candidates "
                "(job_id, source, action, memory_id, content, proposed_content, category, temporal, "
                "evidence, memory_updated_at, reason) "
                "VALUES (%s, 'user_memory', 'replace', %s, %s, 'Wohnt in Dinslaken', 'location', "
                "'permanent', 'Dinslaken statt Duisburg', %s, 'Korrektur des Wohnorts')",
                (job_id, memory_id, "Das ist in der Nähe von Duisburg. (📍 51.4350, 6.7596)", updated_at),
            )
            candidate_id = cursor.lastrowid
            conn.commit()
            cursor.close()
        with self.assertRaisesRegex(ValueError, "alte Vorschau"):
            apply_review(user_id, job_id, candidate_id)
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE review_jobs SET review_version = 2 WHERE id = %s", (job_id,))
            conn.commit()
            cursor.close()
        with patch(
            "tools.geocoding.geocode",
            return_value={
                "lat": 51.5672, "lon": 6.7331,
                "display_name": "Dinslaken, Nordrhein-Westfalen, Deutschland",
            },
        ) as geocode:
            self.assertEqual(apply_review(user_id, job_id, candidate_id), 1)
        geocode.assert_called_once_with("Dinslaken")
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT content FROM user_memory WHERE id = %s", (memory_id,))
            corrected = cursor.fetchone()[0]
            self.assertIn("Dinslaken, Nordrhein-Westfalen", corrected)
            self.assertIn("📍 51.5672, 6.7331", corrected)
            self.assertNotIn("Duisburg", corrected)
            cursor.execute("SELECT latitude, longitude FROM user_memory WHERE id = %s", (memory_id,))
            lat, lon = cursor.fetchone()
            self.assertAlmostEqual(float(lat), 51.5672)
            self.assertAlmostEqual(float(lon), 6.7331)
            cursor.close()

    def test_review_does_not_extract_facts_from_a_puzzle_without_self_disclosure(self):
        from workers.review import _proposals

        manager = Mock()
        result = _proposals(
            manager,
            ["In einem System gelten Regeln. Ein Admin stellt fest, dass ein Snapshot gelöscht wurde."],
            [],
            [],
        )
        self.assertEqual(result, [])
        manager.chat_completion.assert_not_called()

    def test_main_model_review_command_does_not_require_cpu_model(self):
        admin = self.client.post("/auth/login", json={
            "username": "admin", "password": "adminpw8",
        }).json()["token"]
        with patch.dict(os.environ, {"ICE_CPU_MODEL": ""}), \
             patch.object(server.llm_manager, "is_ready", return_value=True), \
             patch("db.review.create_review", side_effect=[91, 92]) as create_review:
            for command in (
                "analysiere die letzten 2 Tage mit Hauptmodell neu",
                "analysiere die letzten 2 Tage neu mit Hauptmodell",
            ):
                with self.subTest(command=command):
                    response = self.client.post("/v1/chat/completions", json={
                        "session_token": admin,
                        "messages": [{"role": "user", "content": command}],
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertIn("Hauptmodell", response.json()["choices"][0]["message"]["content"])
        self.assertEqual(create_review.call_args_list, [
            call("admin", 2, "main"),
            call("admin", 2, "main"),
        ])

    def test_response_language_is_saved_per_user_and_always_injected(self):
        from db.connection import get_connection

        admin = self.client.post("/auth/login", json={"username": "admin", "password": "adminpw8"}).json()["token"]
        created = self.client.post("/auth/create-user", json={"username": "language-user", "session_token": admin}).json()
        token = self.client.post("/auth/login", json={"username": "language-user", "password": created["password"]}).json()["token"]

        def chat(session, message):
            return self.client.post("/v1/chat/completions", json={
                "session_token": session, "messages": [{"role": "user", "content": message}],
                "stream": True, "thinking": True,
            })

        self.assertIn("Englisch", chat(token, "ich bevorzuge antworten in Englisch").text)
        self.assertEqual(chat(token, "Hallo").status_code, 200)
        request = next(r for r in reversed(FakeModel.requests) if r["stream"])
        self.assertIn("Denktext als auch deine Antwort auf Englisch", request["messages"][0]["content"])
        self.assertEqual(chat(admin, "Hallo").status_code, 200)
        request = next(r for r in reversed(FakeModel.requests) if r["stream"])
        self.assertIn("Denktext als auch deine Antwort auf Deutsch", request["messages"][0]["content"])
        self.assertIn("Deutsch", chat(token, "ich bevorzuge antworten in Deutsch").text)
        self.assertEqual(chat(token, "Hello").status_code, 200)
        request = next(r for r in reversed(FakeModel.requests) if r["stream"])
        self.assertIn("Denktext als auch deine Antwort auf Deutsch", request["messages"][0]["content"])
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT content, is_core, expires_at FROM user_memory "
                "WHERE user_id = %s AND category = 'response_language'",
                ("language-user",),
            )
            self.assertEqual(cursor.fetchall(), [("Deutsch", 1, None)])
            cursor.close()

    def test_general_pdc_question_does_not_start_a_live_search(self):
        admin = self.client.post("/auth/login", json={
            "username": "admin", "password": "adminpw8",
        }).json()["token"]
        with patch.object(server, "_web_search_context") as web_search, \
             patch.object(server, "_live_wiki_context_proactive") as wiki_search:
            response = self.client.post("/v1/chat/completions", json={
                "session_token": admin,
                "messages": [{"role": "user", "content": "kennst du die PDC?"}],
            })
        self.assertEqual(response.status_code, 200, response.text)
        web_search.assert_not_called()
        wiki_search.assert_not_called()

    def test_time_and_permanent_locations_in_unrelated_chat(self):
        from db.connection import get_connection

        admin = self.client.post("/auth/login", json={"username": "admin", "password": "adminpw8"}).json()["token"]
        created = self.client.post("/auth/create-user", json={"username": "loc-alice", "session_token": admin}).json()
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO user_memory (user_id, category, content, temporal) VALUES "
                "('loc-alice', 'location', 'Wohnt in Musterstadt', 'permanent'), "
                "('loc-alice', 'location', 'Arbeitet in Beispielstadt', 'permanent'), "
                "('loc-bob', 'location', 'Wohnt in Geheimstadt', 'permanent')"
            )
            cursor.executemany(
                "INSERT INTO user_memory (user_id, category, content, temporal) VALUES ('loc-alice', 'location', %s, 'permanent')",
                [(f"Arbeitet an Ort {i}",) for i in range(21)],
            )
            conn.commit()
            cursor.close()
        login = self.client.post("/auth/login", json={"username": "loc-alice", "password": created["password"]})
        self.assertEqual(login.status_code, 200, login.text)
        payload = {
            "session_token": login.json()["token"], "timezone": "America/New_York",
            "messages": [{"role": "user", "content": "Erzähl mir einen Witz"}],
        }
        response = self.client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        chat = next(r for r in reversed(FakeModel.requests) if r["messages"][-1]["content"] == "Erzähl mir einen Witz" and "Aktuelle Uhrzeit" in r["messages"][0]["content"])
        system = chat["messages"][0]["content"]
        self.assertIn("America/New_York", system)
        self.assertIn("Wohnt in Musterstadt", system)
        self.assertIn("Wohnort nicht mit Arbeitsort verwechseln", system)
        self.assertNotIn("Geheimstadt", system)

    def test_cpu_extraction_stores_hobby_and_named_favorites(self):
        from db.connection import get_connection
        from db.memory import extract_memories_sync

        model = types.SimpleNamespace(
            compact_memory_extraction=True,
            is_ready=lambda role: True,
            chat_completion=lambda **kwargs: json.dumps({"facts": [{
                "subject": "user", "content": "Fährt gerne Achterbahn",
                "category": "hobby", "temporal": "permanent", "ttl": None,
            }]}),
        )
        extract_memories_sync(
            "coaster-test", "Wusstest du, dass ich gerne Achterbahn fahre? "
            "Meine Lieblingsachterbahnen sind Taron und Voltron.", model,
        )
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT category, content, temporal, expires_at FROM user_memory "
                "WHERE user_id = 'coaster-test' ORDER BY id"
            )
            self.assertEqual(cursor.fetchall(), [
                ("hobby", "Fährt gerne Achterbahn", "permanent", None),
                ("preference", "Lieblingsachterbahnen sind Taron und Voltron", "permanent", None),
            ])
            cursor.close()


if __name__ == "__main__":
    unittest.main()
