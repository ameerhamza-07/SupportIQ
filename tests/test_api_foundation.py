"""Offline tests for Stage 8.1."""
import unittest

from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.api.main import create_app
from backend.api.schemas import (
    MAX_QUERY_LENGTH,
    ServiceInfoResponse,
    TicketRequest,
)


class APIFoundationTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def test_root(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"service": "SupportIQ", "docs": "/docs"})

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "check": "liveness"})

    def test_service_info_manual_only(self):
        response = self.client.get("/api/v1/info")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "service": "SupportIQ", "api_version": "v1",
            "review_mode": "manual_only", "automatic_response_allowed": False,
        })

    def test_docs_and_openapi(self):
        self.assertEqual(self.client.get("/docs").status_code, 200)
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()["paths"]), {
            "/", "/health", "/api/v1/info",
            "/api/v1/tickets/analyze", "/api/v1/support/respond",
            "/api/v1/tickets", "/api/v1/tickets/{ticket_id}",
            "/api/v1/tickets/{ticket_id}/messages",
            "/api/v1/tickets/{ticket_id}/status",
            "/api/v1/tickets/{ticket_id}/messages/{message_id}/drafts",
            "/api/v1/reviews", "/api/v1/reviews/{draft_id}",
            "/api/v1/reviews/{draft_id}/decision",
            "/api/v1/reviews/{draft_id}/approved-response",
        })

    def test_query_normalization(self):
        request = TicketRequest(query="  Where is my order?  ")
        self.assertEqual(request.query, "Where is my order?")

    def test_invalid_queries(self):
        for value in ("", "   ", None, 123, True, [], {}):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    TicketRequest(query=value)

    def test_query_length_boundary(self):
        self.assertEqual(
            len(TicketRequest(query="a" * MAX_QUERY_LENGTH).query),
            MAX_QUERY_LENGTH,
        )
        with self.assertRaises(ValidationError):
            TicketRequest(query="a" * (MAX_QUERY_LENGTH + 1))

    def test_missing_and_extra_fields(self):
        for payload in ({}, {"query": "Refund please", "approved": True}):
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    TicketRequest.model_validate(payload)

    def test_auto_response_cannot_be_enabled(self):
        with self.assertRaises(ValidationError):
            ServiceInfoResponse(automatic_response_allowed=True)

    def test_validation_error_does_not_echo_input(self):
        # Test-only endpoint; not registered in the production app.
        @self.app.post("/test-validation")
        def validate(body: TicketRequest):
            return body

        marker = "synthetic-secret-123"
        response = self.client.post(
            "/test-validation",
            json={"query": {"credential": marker}},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": "Invalid request."})
        self.assertNotIn(marker, response.text)

    def test_invalid_json_is_sanitized(self):
        @self.app.post("/test-validation")
        def validate(body: TicketRequest):
            return body

        response = self.client.post(
            "/test-validation",
            content='{"query":',
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": "Invalid request."})


if __name__ == "__main__":
    unittest.main()
