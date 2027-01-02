import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from menu import app as menu


class MenuTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(menu.app)
        self.user = {"id": 1, "username": "tester", "is_admin": False}

    def tearDown(self):
        menu.app.dependency_overrides.clear()

    def test_login_required_for_modules_and_admin(self):
        self.assertEqual(self.client.get("/api/modules").status_code, 401)
        self.assertEqual(self.client.get("/api/admin/users").status_code, 401)

    def test_non_admin_cannot_change_permissions(self):
        menu.app.dependency_overrides[menu.current_user] = lambda: self.user
        self.assertEqual(self.client.put("/api/admin/users/2/permissions", json={
            "module": "images", "capability": "manage", "enabled": True,
        }).status_code, 403)

    def test_modules_remain_closed_until_secure_adapters_exist(self):
        menu.app.dependency_overrides[menu.current_user] = lambda: self.user
        with patch.object(menu, "connection") as connect:
            cursor = connect.return_value.__enter__.return_value.cursor.return_value
            cursor.fetchall.return_value = [("chat", "use")]
            response = self.client.get("/api/modules")
        self.assertEqual(response.status_code, 200)
        rows = {item["id"]: item for item in response.json()}
        self.assertTrue(rows["chat"]["allowed"])
        self.assertFalse(rows["images"]["allowed"])
        self.assertTrue(all(not item["available"] for item in rows.values()))

    def test_forged_identity_header_does_not_authenticate(self):
        response = self.client.get("/api/me", headers={"X-User": "admin", "X-Role": "admin"})
        self.assertEqual(response.status_code, 401)

    def test_foreign_origin_cannot_mutate_permissions(self):
        menu.app.dependency_overrides[menu.current_user] = lambda: {
            **self.user, "is_admin": True,
        }
        response = self.client.put("/api/admin/users/2/permissions",
                                  headers={"Origin": "https://evil.invalid"}, json={
            "module": "images", "capability": "manage", "enabled": True,
        })
        self.assertEqual(response.status_code, 403)

    def test_login_stores_only_token_hash_and_logout_removes_it(self):
        hashed = menu.hash_password("correct-password")
        with patch.object(menu, "connection") as connect:
            cursor = connect.return_value.__enter__.return_value.cursor.return_value
            cursor.fetchone.return_value = {
                **self.user, "password_hash": hashed,
            }
            response = self.client.post("/api/login", json={
                "username": "tester", "password": "correct-password",
            })
            self.assertEqual(response.status_code, 200)
            token = response.cookies[menu.COOKIE]
            inserts = [call.args for call in cursor.execute.call_args_list
                       if "INSERT INTO menu_sessions" in call.args[0]]
            self.assertNotIn(token, inserts[0][1])
            self.assertEqual(inserts[0][1][0], menu.hashlib.sha256(token.encode()).hexdigest())
        menu.app.dependency_overrides[menu.current_user] = lambda: self.user
        with patch.object(menu, "connection"):
            self.assertEqual(self.client.post("/api/logout").status_code, 200)
        self.assertNotIn(menu.COOKIE, self.client.cookies)

    def test_wrong_password_has_no_session(self):
        with patch.object(menu, "connection") as connect:
            cursor = connect.return_value.__enter__.return_value.cursor.return_value
            cursor.fetchone.return_value = {
                **self.user, "password_hash": menu.hash_password("correct-password"),
            }
            response = self.client.post("/api/login", json={
                "username": "tester", "password": "wrong",
            })
        self.assertEqual(response.status_code, 401)
        self.assertNotIn(menu.COOKIE, response.cookies)


if __name__ == "__main__":
    unittest.main()
