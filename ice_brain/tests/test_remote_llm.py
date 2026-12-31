import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from remote_llm import RemoteLLMManager


class Handler(BaseHTTPRequestHandler):
    requests = []
    truncate = False

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(payload)
        self.send_response(200)
        self.end_headers()
        if payload["stream"]:
            self.wfile.write(b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n')
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n')
            if not self.truncate:
                self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.wfile.write(b'{"choices":[{"message":{"content":"answer"}}]}')


class RemoteLLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.manager = RemoteLLMManager(
            f"http://127.0.0.1:{cls.server.server_port}", "qwen3"
        )

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        Handler.requests.clear()
        Handler.truncate = False
        self.messages = [SimpleNamespace(role="user", content="Hallo")]

    def test_internal_request_disables_thinking(self):
        self.assertEqual(self.manager.chat_completion("router", self.messages), "answer")
        self.assertFalse(Handler.requests[-1]["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(self.manager.is_ready("router"))

    def test_stream_preserves_reasoning_and_done(self):
        events = list(self.manager.chat_completion_stream("main", self.messages))
        self.assertIn("reasoning_content", events[0])
        self.assertIn("answer", events[1])
        self.assertEqual(events[2], "data: [DONE]\n\n")
        self.assertTrue(Handler.requests[-1]["chat_template_kwargs"]["enable_thinking"])

    def test_unknown_role_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.chat_completion("other", self.messages)

    def test_truncated_stream_is_not_reported_as_success(self):
        Handler.truncate = True
        with self.assertRaisesRegex(RuntimeError, "without a completion marker"):
            list(self.manager.chat_completion_stream("main", self.messages))


if __name__ == "__main__":
    unittest.main()
