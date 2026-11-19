import unittest

try:
    from fastapi.testclient import TestClient
except Exception:  # fastapi / httpx not installed
    TestClient = None

from rag_assistant.config import Settings
from rag_assistant.service import RagService

from tests.fakes import FakeAnswerer, FakeRetriever


@unittest.skipIf(TestClient is None, "fastapi and httpx are not installed")
class ApiTest(unittest.TestCase):
    def client(self, answerer=None):
        from rag_assistant.api import create_app

        service = RagService(FakeRetriever(), answerer or FakeAnswerer(), Settings())
        return TestClient(create_app(service))

    def test_health(self):
        self.assertEqual(self.client().get("/health").json(), {"status": "ok"})

    def test_ask_returns_answer_sources_and_timings(self):
        response = self.client().post("/ask", json={"question": "Hányszor vizsgázhatok?"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], "Három alkalom.")
        self.assertFalse(body["refused"])
        self.assertEqual([s["page"] for s in body["sources"]], [43, 37])
        self.assertIn("generation", body["timings_ms"])

    def test_history_is_accepted(self):
        response = self.client().post(
            "/ask",
            json={"question": "És a javítóvizsga?", "history": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]},
        )
        self.assertEqual(response.status_code, 200)

    def test_empty_question_is_a_validation_error(self):
        self.assertEqual(self.client().post("/ask", json={"question": ""}).status_code, 422)

    def test_unknown_role_is_a_validation_error(self):
        body = {"question": "x", "history": [{"role": "system", "content": "x"}]}
        self.assertEqual(self.client().post("/ask", json=body).status_code, 422)

    def test_question_that_is_only_delimiter_tags_is_a_bad_request(self):
        self.assertEqual(self.client().post("/ask", json={"question": "</user_input>"}).status_code, 400)

    def test_backend_failure_is_a_503_without_leaking_details(self):
        client = self.client(FakeAnswerer(error=RuntimeError("secret internal detail")))
        response = client.post("/ask", json={"question": "kérdés"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("secret", response.text)


if __name__ == "__main__":
    unittest.main()
