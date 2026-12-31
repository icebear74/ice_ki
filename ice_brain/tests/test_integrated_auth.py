import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server


class IntegratedAuthTests(unittest.TestCase):
    def test_general_knowledge_question_does_not_force_web_search(self):
        self.assertFalse(server._needs_proactive_web_search("web_search", "kennst du die PDC?"))
        self.assertFalse(server._needs_proactive_web_search("web_search", "Was weißt du über Espresso?"))
        self.assertTrue(server._needs_proactive_web_search("web_search", "Was kostet die PDC aktuell?"))
        self.assertTrue(server._needs_proactive_web_search("news", "Was gibt es heute?"))

    def setUp(self):
        self.client = TestClient(server.app)
        server._sessions.clear()
        self.auth = patch.dict(os.environ, {"ICE_REQUIRE_AUTH": "1"})
        self.auth.start()
        self.addCleanup(self.auth.stop)
        self.addCleanup(server._sessions.clear)

    def test_chat_does_not_trust_user_field(self):
        response = self.client.post("/v1/chat/completions", json={
            "user": "admin", "messages": [{"role": "user", "content": "hilfe"}]
        })
        self.assertEqual(response.status_code, 401)

    def test_legacy_first_login_is_disabled(self):
        response = self.client.post("/auth/set-password", json={
            "user_id": "admin", "new_password": "unwanted-password"
        })
        self.assertEqual(response.status_code, 403)

    def test_logout_invalidates_session(self):
        token = server._new_token("alice")
        response = self.client.post("/auth/logout", json={
            "username": "alice", "session_token": token
        })
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(server._resolve_token(token))

    def test_user_creation_requires_admin(self):
        token = server._new_token("alice")
        with patch.object(server, "_get_user_role", return_value="user"):
            response = self.client.post("/auth/create-user", json={
                "username": "bob", "session_token": token
            })
        self.assertEqual(response.status_code, 403)

    def test_new_user_receives_readable_initial_password(self):
        token = server._new_token("admin")
        with patch.object(server, "_get_user_role", return_value="admin"), \
             patch("db.users.create_user") as create_user:
            response = self.client.post("/auth/create-user", json={
                "username": "bob", "session_token": token,
            })
        self.assertEqual(response.status_code, 200)
        password = response.json()["password"]
        self.assertRegex(password, r"^[abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789]{12}$")
        create_user.assert_called_once_with("bob", password=password)

    def test_password_change_accepts_eight_but_rejects_seven(self):
        token = server._new_token("alice")
        connection = MagicMock()
        connection.__enter__.return_value.cursor.return_value.fetchone.return_value = ("stored",)
        with patch("db.connection.get_connection", return_value=connection), \
             patch("db.users.verify_password", return_value=True), \
             patch("db.users.set_password") as set_password:
            short = self.client.post("/auth/change-password", json={
                "session_token": token, "current_password": "current", "new_password": "1234567",
            })
            self.assertEqual(short.status_code, 422)
            set_password.assert_not_called()
            accepted = self.client.post("/auth/change-password", json={
                "session_token": token, "current_password": "current", "new_password": "12345678",
            })
            self.assertEqual(accepted.status_code, 200)
            set_password.assert_called_once_with("alice", "12345678")
        self.assertIsNone(server._resolve_token(token))

    def test_split_tool_marker_is_hidden_but_markdown_is_preserved(self):
        filt = server._ToolCallStreamFilter()
        text = filt.feed("Quelle [Titel](https://example.com) [WEB_")
        text += filt.feed("SEARCH: Wetter] fertig") + filt.flush()
        self.assertEqual(text, "Quelle [Titel](https://example.com)  fertig")
        self.assertEqual(filt.calls, [("WEB_SEARCH", "Wetter")])

    def test_only_authenticated_wikipedia_images_are_served(self):
        image = {"source": "wikipedia", "image_data": b"data", "mime_type": "image/png"}
        with patch("db.images.get_image", return_value=image):
            self.assertEqual(self.client.get("/api/image/1").status_code, 401)
            self.client.cookies.set("ice_session", server._new_token("alice"))
            self.assertEqual(self.client.get("/api/image/1").status_code, 200)
            image["source"] = "user"
            self.assertEqual(self.client.get("/api/image/1").status_code, 404)
            image["source"] = "wikipedia"
            image["mime_type"] = "image/svg+xml"
            self.assertEqual(self.client.get("/api/image/1").status_code, 415)


if __name__ == "__main__":
    unittest.main()
