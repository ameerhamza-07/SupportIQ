"""Stage 8.3: offline HTTP security regressions."""
import asyncio
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.api import ai_services
from backend.api.http_protection import HTTPProtectionMiddleware
from backend.api.main import create_app
from backend.api.security import APISettings

AGENT = "a" * 43          # Synthetic test fixtures, never deployment credentials.
CUSTOMER = "c" * 43
AGENT_HEADER = {"X-API-Key": AGENT}
CUSTOMER_HEADER = {"X-API-Key": CUSTOMER}
ANALYZE = "/api/v1/tickets/analyze"
RESPOND = "/api/v1/support/respond"
ORIGIN = "http://localhost:5173"
PAYLOAD = {"query": "Where is my order?"}
SECRET = "synthetic-internal-secret"


class APISecurityTests(unittest.TestCase):
    def setUp(self):
        self.settings = APISettings(agent_key=AGENT, customer_key=CUSTOMER)
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        # Block at existing guardrail by default to avoid even local model calls.
        self.screen = self.start_patch("screen_query", {"blocked": True})
        self.analyze = self.start_patch("analyze_query", {})
        self.rag = self.start_patch("run_support_pipeline", {})

    def start_patch(self, name, result):
        patcher = patch.object(ai_services, name, return_value=result)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def post(self, route, headers=None, client=None):
        return (client or self.client).post(route, json=PAYLOAD, headers=headers)

    def test_public_health_without_key(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.screen.assert_not_called()

    def test_missing_key(self):
        for route in (ANALYZE, RESPOND):
            response = self.post(route)
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.headers["www-authenticate"], "APIKey")
        self.screen.assert_not_called()

    def test_incorrect_key(self):
        response = self.post(RESPOND, {"X-API-Key": "z" * 43})
        self.assertEqual(response.status_code, 401)
        self.assertNotIn("z" * 43, response.text)
        self.screen.assert_not_called()

    def test_duplicate_key_header(self):
        response = self.post(ANALYZE, [
            ("X-API-Key", AGENT), ("X-API-Key", CUSTOMER)
        ])
        self.assertEqual(response.status_code, 401)
        self.screen.assert_not_called()

    def test_customer_cannot_analyze(self):
        self.assertEqual(self.post(ANALYZE, CUSTOMER_HEADER).status_code, 403)
        self.screen.assert_not_called()

    def test_agent_can_analyze(self):
        self.assertEqual(self.post(ANALYZE, AGENT_HEADER).status_code, 200)
        self.screen.assert_called_once_with(PAYLOAD["query"])

    def test_customer_can_request_safe_support(self):
        response = self.post(RESPOND, CUSTOMER_HEADER)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["approved"])
        self.assertFalse(response.json()["automatic_response_allowed"])
        self.rag.assert_not_called()

    def test_agent_can_request_safe_support(self):
        self.assertEqual(self.post(RESPOND, AGENT_HEADER).status_code, 200)

    def test_missing_configuration_fails_closed(self):
        with TestClient(create_app(APISettings())) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(self.post(RESPOND, AGENT_HEADER, client).status_code, 503)
        self.screen.assert_not_called()

    def test_identical_keys_fail_closed(self):
        settings = APISettings(agent_key=AGENT, customer_key=AGENT)
        with TestClient(create_app(settings)) as client:
            self.assertEqual(self.post(RESPOND, AGENT_HEADER, client).status_code, 503)
        self.screen.assert_not_called()

    def test_key_not_in_settings_repr(self):
        self.assertNotIn(AGENT, repr(self.settings))
        self.assertNotIn(CUSTOMER, repr(self.settings))

    def test_openapi_security_scheme(self):
        spec = self.client.get("/openapi.json").json()
        self.assertEqual(spec["components"]["securitySchemes"]["SupportIQKey"]["name"],
                         "X-API-Key")
        for route in (ANALYZE, RESPOND):
            self.assertIn({"SupportIQKey": []}, spec["paths"][route]["post"]["security"])

    def test_allowed_cors_preflight(self):
        response = self.client.options(RESPOND, headers={
            "Origin": ORIGIN, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-api-key,content-type",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], ORIGIN)
        self.screen.assert_not_called()

    def test_disallowed_cors_preflight(self):
        response = self.client.options(RESPOND, headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_cors_on_auth_error(self):
        response = self.post(RESPOND, {"Origin": ORIGIN})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.headers["access-control-allow-origin"], ORIGIN)

    def test_oversized_body_rejected(self):
        response = self.client.post(
            RESPOND, content=b"x" * (self.settings.max_body_bytes + 1),
            headers={**AGENT_HEADER, "Content-Type": "application/json", "Origin": ORIGIN},
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.headers["access-control-allow-origin"], ORIGIN)
        self.screen.assert_not_called()

    def test_chunked_body_without_content_length(self):
        downstream = []
        async def app(scope, receive, send):
            downstream.append(True)
        guard = HTTPProtectionMiddleware(app, max_body_bytes=8, body_timeout_seconds=1)
        chunks = iter([
            {"type": "http.request", "body": b"12345", "more_body": True},
            {"type": "http.request", "body": b"6789", "more_body": False},
        ])
        messages = []
        async def receive():
            return next(chunks)
        async def send(message):
            messages.append(message)
        asyncio.run(guard({"type": "http", "method": "POST", "headers": []},
                          receive, send))
        self.assertEqual(messages[0]["status"], 413)
        self.assertEqual(downstream, [])

    def test_rate_limit_and_window_reset(self):
        app = create_app(replace(self.settings, requests_per_minute=2))
        now = [100.0]
        app.state.admission.clock = lambda: now[0]
        with TestClient(app) as client:
            for _ in range(2):
                self.assertEqual(self.post(RESPOND, AGENT_HEADER, client).status_code, 200)
            response = self.post(RESPOND, AGENT_HEADER, client)
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.headers["retry-after"], "60")
            # Separate credential roles have separate quotas.
            self.assertEqual(self.post(RESPOND, CUSTOMER_HEADER, client).status_code, 200)
            now[0] += 60
            self.assertEqual(self.post(RESPOND, AGENT_HEADER, client).status_code, 200)

    def test_global_concurrency_cap_and_release(self):
        entered, release = Event(), Event()
        def slow_screen(query):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test synchronization timed out.")
            return {"blocked": True}
        self.screen.side_effect = slow_screen
        with ThreadPoolExecutor(max_workers=1) as pool:
            with TestClient(self.app) as other:
                first = pool.submit(self.post, RESPOND, AGENT_HEADER, other)
                try:
                    self.assertTrue(entered.wait(3))
                    rejected = self.post(RESPOND, CUSTOMER_HEADER)
                    self.assertEqual(rejected.status_code, 503)
                    self.assertEqual(rejected.headers["retry-after"], "1")
                    self.assertEqual(self.screen.call_count, 1)
                finally:
                    release.set()
                self.assertEqual(first.result(timeout=5).status_code, 200)
        self.assertEqual(self.post(RESPOND, CUSTOMER_HEADER).status_code, 200)
        self.assertEqual(self.app.state.admission.active, 0)

    def test_inference_error_releases_capacity(self):
        self.screen.side_effect = RuntimeError(SECRET)
        response = self.post(RESPOND, AGENT_HEADER)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(SECRET, response.text)
        self.screen.side_effect = None
        self.assertEqual(self.post(RESPOND, AGENT_HEADER).status_code, 200)
        self.assertEqual(self.app.state.admission.active, 0)

    def test_unhandled_error_is_sanitized(self):
        @self.app.get("/test-only-error")
        def fail():
            raise RuntimeError(SECRET)
        response = self.client.get("/test-only-error", headers={"Origin": ORIGIN})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Internal server error."})
        self.assertEqual(response.headers["access-control-allow-origin"], ORIGIN)
        self.assertNotIn(SECRET, response.text)

    def test_sensitive_response_headers(self):
        response = self.post(RESPOND, CUSTOMER_HEADER)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")

    def test_wildcard_origin_rejected(self):
        with self.assertRaises(ValueError):
            APISettings(allowed_origins=("*",))


if __name__ == "__main__":
    unittest.main()
