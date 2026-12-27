"""Mocked HTTP and adapter contract tests. No live AI or cloud calls."""
import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend.api import ai_services
from backend.api.main import create_app
from backend.api.security import APISettings

ANALYZE = "/api/v1/tickets/analyze"
RESPOND = "/api/v1/support/respond"
QUERY = "My payment failed but money was deducted."
SECRET = "synthetic-internal-draft-secret"


class APIServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(
            create_app(APISettings(agent_key="a" * 43, customer_key="c" * 43)),
            headers={"X-API-Key": "a" * 43},
        )
        self.addCleanup(self.client.close)
        self.screen = self.start_patch("screen_query", {"blocked": False})
        self.analyze = self.start_patch("analyze_query", {
            "intent": "payment_issue", "category": "PAYMENT",
            "confidence": 0.8482, "priority": "Critical",
            "sentiment": "Negative", "sla_minutes": 15,
            "requires_human_review": False, "query": SECRET,
            "internal_metadata": SECRET,
        })
        self.rag = self.start_patch("run_support_pipeline", {
            "status": "draft_generated",
            "requires_human_review": True,
            "automatic_response_allowed": False,
            "response": {"answer": SECRET},
            "retrieval": {"evidence": [SECRET]},
            "generation": {"attempts": 1},
        })
        self.view = self.start_patch("customer_view", {
            "message": SECRET, "status": "pending_human_review",
            "approved": False, "citations": [],
        })

    def start_patch(self, method, value):
        patcher = patch.object(ai_services, method, return_value=value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def post(self, route, query=QUERY):
        return self.client.post(route, json={"query": query})

    def test_analysis_projection(self):
        response = self.post(ANALYZE, "  " + QUERY + "  ")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "analyzed", "intent": "payment_issue",
            "category": "PAYMENT", "confidence": 0.8482,
            "priority": "Critical", "sentiment": "Negative",
            "sla_minutes": 15, "requires_human_review": True,
            "automatic_response_allowed": False,
        })
        self.screen.assert_called_once_with(QUERY)
        self.analyze.assert_called_once_with(QUERY)
        self.rag.assert_not_called()

    def test_support_only_safe_acknowledgment(self):
        response = self.post(RESPOND)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "human_review_required",
            "message": "Human review is required before a support answer can be provided.",
            "approved": False, "citations": [],
            "requires_human_review": True, "automatic_response_allowed": False,
            "review_queued": False,
        })
        self.assertNotIn(SECRET, response.text)
        self.rag.assert_called_once_with(QUERY)
        self.view.assert_called_once_with(self.rag.return_value)
        self.analyze.assert_not_called()

    def test_blocked_analysis_skips_inference(self):
        self.screen.return_value = {"blocked": True, "reasons": [SECRET]}
        response = self.post(ANALYZE)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "security_review_required")
        self.assertIsNone(response.json()["intent"])
        self.assertNotIn(SECRET, response.text)
        self.analyze.assert_not_called()
        self.rag.assert_not_called()

    def test_blocked_support_skips_rag(self):
        self.screen.return_value = {"blocked": True, "reasons": [SECRET]}
        response = self.post(RESPOND)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "security_review_required")
        self.assertNotIn(SECRET, response.text)
        self.rag.assert_not_called()
        self.view.assert_not_called()

    def test_downstream_security_block(self):
        self.rag.return_value["status"] = "security_blocked"
        response = self.post(RESPOND)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "security_review_required")
        self.assertNotIn(SECRET, response.text)

    def test_fallback_is_manual_only(self):
        self.rag.return_value["status"] = "fallback"
        response = self.post(RESPOND)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["approved"])
        self.assertFalse(response.json()["review_queued"])

    def test_malformed_security_decision_fails_closed(self):
        self.screen.return_value = {"blocked": "false"}
        for route in (ANALYZE, RESPOND):
            self.assertEqual(self.post(route).status_code, 503)
        self.analyze.assert_not_called()
        self.rag.assert_not_called()

    def test_invalid_payloads_skip_services(self):
        for route in (ANALYZE, RESPOND):
            for payload in ({}, {"query": "  "}, {"query": 42},
                            {"query": QUERY, "approved": True},
                            {"query": "x" * 10001}):
                response = self.client.post(route, json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json(), {"detail": "Invalid request."})
        self.screen.assert_not_called()
        self.analyze.assert_not_called()
        self.rag.assert_not_called()

    def test_analysis_error_is_sanitized(self):
        self.analyze.side_effect = RuntimeError(SECRET)
        response = self.post(ANALYZE)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Support service unavailable."})

    def test_support_error_is_sanitized(self):
        self.rag.side_effect = RuntimeError(SECRET)
        response = self.post(RESPOND)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Support service unavailable."})

    def test_invalid_analysis_labels_are_rejected(self):
        self.analyze.return_value["intent"] = SECRET
        response = self.post(ANALYZE)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(SECRET, response.text)

    def test_invalid_confidence_is_rejected(self):
        self.analyze.return_value["confidence"] = float("nan")
        self.assertEqual(self.post(ANALYZE).status_code, 503)

    def test_automatic_response_policy_violation(self):
        self.rag.return_value["automatic_response_allowed"] = True
        self.assertEqual(self.post(RESPOND).status_code, 503)
        self.view.assert_not_called()

    def test_human_review_policy_violation(self):
        self.rag.return_value["requires_human_review"] = False
        self.assertEqual(self.post(RESPOND).status_code, 503)

    def test_approved_view_is_rejected(self):
        self.view.return_value["approved"] = True
        self.assertEqual(self.post(RESPOND).status_code, 503)

    def test_cited_unapproved_view_is_rejected(self):
        self.view.return_value["citations"] = ["S1"]
        self.assertEqual(self.post(RESPOND).status_code, 503)

    def test_openapi_has_typed_post_endpoints(self):
        schema = self.client.get("/openapi.json").json()
        for path in (ANALYZE, RESPOND):
            operation = schema["paths"][path]["post"]
            self.assertIn("requestBody", operation)
            self.assertIn("200", operation["responses"])


class AdapterTests(unittest.TestCase):
    def test_lazy_adapters_delegate_to_existing_interfaces(self):
        specs = {
            "security_guardrails": "inspect_request",
            "ticket_intelligence": "analyze_ticket",
            "rag_pipeline": "run_safe_rag_pipeline",
            "safe_response": "get_customer_view",
        }
        modules = {}
        mocks = {}
        for filename, function in specs.items():
            name = "backend.services." + filename
            module = ModuleType(name)
            mock = Mock(return_value={})
            setattr(module, function, mock)
            modules[name] = module
            mocks[function] = mock

        with patch.dict(sys.modules, modules):
            ai_services.screen_query(QUERY)
            ai_services.analyze_query(QUERY)
            ai_services.run_support_pipeline(QUERY)
            ai_services.customer_view({"status": "fallback"})

        mocks["inspect_request"].assert_called_once_with(QUERY)
        mocks["analyze_ticket"].assert_called_once_with(
            text=QUERY, classifier_backend="semantic"
        )
        mocks["run_safe_rag_pipeline"].assert_called_once_with(
            query=QUERY, include_similar_tickets=False
        )
        mocks["get_customer_view"].assert_called_once_with({"status": "fallback"})


if __name__ == "__main__":
    unittest.main()
