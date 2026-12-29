"""Offline review workflow tests. No model, cloud, or real customer data."""
import unittest
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.pool import StaticPool

from backend.api import ai_services, review_service, review_routes
from backend.api.main import create_app
from backend.api.security import APISettings
from backend.database.models import Base, Ticket, TicketMessage, ResponseDraft, DraftReview
from backend.database.session import get_db_session, make_session_factory

AGENT = {"X-API-Key": "a" * 43}
CUSTOMER = {"X-API-Key": "c" * 43}
REVIEW = "/api/v1/reviews"
ORIGINAL = "Synthetic internal policy draft."
APPROVED = "Please contact support to confirm the status."
SECRET = "synthetic-exception-secret"


def sample_result():
    return {
        "status": "draft_generated", "requires_human_review": True,
        "automatic_response_allowed": False,
        "security": {"blocked": False, "reasons": []},
        "response": {"answer": ORIGINAL, "citations": ["S1"],
                     "evidence_sufficient": True, "requires_human_review": True},
        "validation": {"response_schema": "passed", "citation_membership": "passed",
                       "grounding_status": "grounded"},
        "cited_sources": [{"citation_id": "S1", "chunk_id": "KB-REFUND-001:v1.0.0:0004",
                           "document_version": "1.0.0"}],
    }


class DraftReviewTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://", poolclass=StaticPool,
                                    connect_args={"check_same_thread": False})
        self.addCleanup(self.engine.dispose)

        @event.listens_for(self.engine, "connect")
        def enable_fk(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")

        Base.metadata.create_all(self.engine)
        self.factory = make_session_factory(self.engine)
        with self.factory.begin() as db:
            message = TicketMessage(ticket=Ticket(), content="Where is my refund?")
            db.add(message)
            db.flush()
            self.ticket_id = str(message.ticket_id)
            self.message_id = str(message.id)
        self.generate_url = (f"/api/v1/tickets/{self.ticket_id}"
                             f"/messages/{self.message_id}/drafts")
        self.app = create_app(APISettings(agent_key=AGENT["X-API-Key"],
                                         customer_key=CUSTOMER["X-API-Key"],
                                         requests_per_minute=100))

        def override():
            with self.factory() as db:
                yield db

        self.app.dependency_overrides[get_db_session] = override
        self.client = TestClient(self.app, headers=AGENT)
        self.addCleanup(self.client.close)
        self.screen = self.stub(ai_services, "screen_query", {"blocked": False})
        self.rag = self.stub(ai_services, "run_support_pipeline", sample_result())
        self.view = self.stub(ai_services, "customer_view", {"approved": False, "citations": []})
        self.guard = self.stub(review_service, "screen_output", None)

    def stub(self, module, name, result):
        patcher = patch.object(module, name, return_value=result)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def generate(self):
        return self.client.post(self.generate_url)

    def draft_id(self):
        response = self.generate()
        self.assertEqual(response.status_code, 201)
        return response.json()["id"]

    def approve(self, draft_id, text=APPROVED):
        return self.client.post(f"{REVIEW}/{draft_id}/decision", json={
            "decision": "approved", "approved_text": text, "verified": True,
        })

    def count(self, model):
        with self.factory() as db:
            return db.scalar(select(func.count()).select_from(model))

    def test_generation_persists_safe_draft(self):
        response = self.generate()
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(body["review_status"], "pending")
        self.assertTrue(body["requires_human_review"])
        self.assertFalse(body["automatic_response_allowed"])
        self.assertNotIn(ORIGINAL, response.text)
        self.assertEqual(self.count(ResponseDraft), 1)
        self.assertEqual(self.count(DraftReview), 0)
        self.rag.assert_called_once_with("Where is my refund?")

    def test_repeat_generation_reuses_draft(self):
        first = self.draft_id()
        response = self.generate()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["id"], first)
        self.assertEqual(self.rag.call_count, 1)
        self.assertEqual(self.count(ResponseDraft), 1)

    def test_queue_and_agent_detail(self):
        draft_id = self.draft_id()
        queue = self.client.get(REVIEW).json()
        self.assertEqual(queue["total"], 1)
        self.assertNotIn("answer", queue["items"][0])
        detail = self.client.get(f"{REVIEW}/{draft_id}").json()
        self.assertEqual(detail["answer"], ORIGINAL)
        self.assertIn("KB-REFUND-001:v1.0.0:0004", detail["citations"][0])

    def test_unapproved_response_blocked(self):
        draft_id = self.draft_id()
        response = self.client.get(f"{REVIEW}/{draft_id}/approved-response")
        self.assertEqual(response.status_code, 409)
        self.assertNotIn(ORIGINAL, response.text)

    def test_approval_records_role_and_edited_text(self):
        draft_id = self.draft_id()
        response = self.approve(draft_id)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["reviewer"], "agent")
        self.assertEqual(response.json()["decision"], "approved")
        with self.factory() as db:
            draft = db.scalar(select(ResponseDraft))
            review = db.scalar(select(DraftReview))
            self.assertEqual(draft.answer, ORIGINAL)
            self.assertEqual(review.approved_text, APPROVED)
        self.assertEqual(self.client.get(REVIEW).json()["total"], 0)

    def test_approved_response_returns_only_reviewed_text(self):
        draft_id = self.draft_id()
        self.assertEqual(self.approve(draft_id).status_code, 201)
        response = self.client.get(f"{REVIEW}/{draft_id}/approved-response")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["message"], APPROVED)
        self.assertTrue(response.json()["approved"])
        self.assertFalse(response.json()["automatic_response_allowed"])
        self.assertNotIn(ORIGINAL, response.text)

    def test_rejection_terminal_and_no_publication(self):
        draft_id = self.draft_id()
        response = self.client.post(f"{REVIEW}/{draft_id}/decision", json={"decision": "rejected"})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.client.get(REVIEW).json()["total"], 0)
        self.assertEqual(self.client.get(f"{REVIEW}/{draft_id}/approved-response").status_code, 409)
        self.assertEqual(self.approve(draft_id).status_code, 409)
        self.assertEqual(self.count(DraftReview), 1)

    def test_duplicate_approval_conflict(self):
        draft_id = self.draft_id()
        self.assertEqual(self.approve(draft_id).status_code, 201)
        self.assertEqual(self.approve(draft_id, "Different text.").status_code, 409)
        self.assertEqual(self.count(DraftReview), 1)

    def test_missing_review_confirmation_and_spoofed_actor(self):
        draft_id = self.draft_id()
        for body in (
            {"decision": "approved", "approved_text": APPROVED},
            {"decision": "approved", "verified": True},
            {"decision": "approved", "approved_text": APPROVED, "verified": False},
            {"decision": "approved", "approved_text": APPROVED, "verified": True,
             "reviewer": "administrator"},
            {"decision": "rejected", "approved_text": APPROVED},
            {"decision": "pending"},
        ):
            self.assertEqual(self.client.post(f"{REVIEW}/{draft_id}/decision", json=body).status_code, 422)
        self.assertEqual(self.count(DraftReview), 0)

    def test_unsafe_approval_fails_closed(self):
        draft_id = self.draft_id()
        self.guard.side_effect = review_service.UnsafeReviewText()
        self.assertEqual(self.approve(draft_id).status_code, 422)
        self.assertEqual(self.count(DraftReview), 0)

    def test_output_rechecked_on_retrieval(self):
        draft_id = self.draft_id()
        self.assertEqual(self.approve(draft_id).status_code, 201)
        self.guard.side_effect = review_service.UnsafeReviewText()
        response = self.client.get(f"{REVIEW}/{draft_id}/approved-response")
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(APPROVED, response.text)

    def test_no_customer_access_to_any_review_route(self):
        draft_id = self.draft_id()
        paths = [("POST", self.generate_url, None), ("GET", REVIEW, None),
                 ("GET", f"{REVIEW}/{draft_id}", None),
                 ("POST", f"{REVIEW}/{draft_id}/decision", {"decision": "rejected"}),
                 ("GET", f"{REVIEW}/{draft_id}/approved-response", None)]
        with TestClient(self.app) as external:
            for method, path, body in paths:
                kwargs = {} if body is None else {"json": body}
                self.assertEqual(external.request(method, path, **kwargs).status_code, 401)
                response = external.request(method, path, headers=CUSTOMER, **kwargs)
                self.assertEqual(response.status_code, 403)
                self.assertNotIn(ORIGINAL, response.text)
        self.assertEqual(self.rag.call_count, 1)
        self.assertEqual(self.count(DraftReview), 0)

    def test_cross_ticket_message_rejected_before_inference(self):
        path = f"/api/v1/tickets/{uuid4()}/messages/{self.message_id}/drafts"
        self.assertEqual(self.client.post(path).status_code, 404)
        self.rag.assert_not_called()

    def test_closed_ticket_rejected_before_inference(self):
        self.assertEqual(self.client.post(f"/api/v1/tickets/{self.ticket_id}/status",
                                         json={"status": "resolved"}).status_code, 200)
        self.assertEqual(self.generate().status_code, 409)
        self.rag.assert_not_called()

    def test_fallback_not_persisted(self):
        self.rag.return_value["status"] = "fallback"
        self.assertEqual(self.generate().status_code, 409)
        self.assertEqual(self.count(ResponseDraft), 0)

    def test_security_blocked_not_persisted(self):
        self.rag.return_value["status"] = "security_blocked"
        self.assertEqual(self.generate().status_code, 422)
        self.assertEqual(self.count(ResponseDraft), 0)

    def test_input_guard_blocks_before_inference(self):
        self.screen.return_value = {"blocked": True}
        self.assertEqual(self.generate().status_code, 422)
        self.rag.assert_not_called()
        self.assertEqual(self.count(ResponseDraft), 0)

    def test_bad_citation_reference_fails_closed(self):
        self.rag.return_value["cited_sources"][0]["citation_id"] = "S2"
        self.assertEqual(self.generate().status_code, 503)
        self.assertEqual(self.count(ResponseDraft), 0)

    def test_manual_mode_violation_fails_closed(self):
        self.rag.return_value["automatic_response_allowed"] = True
        self.assertEqual(self.generate().status_code, 503)
        self.assertEqual(self.count(ResponseDraft), 0)

    def test_grounding_false_negative_retained_for_manual_review(self):
        self.rag.return_value["validation"]["grounding_status"] = "not_grounded"
        response = self.generate()
        self.assertEqual(response.status_code, 201)
        self.assertFalse(response.json()["evidence_sufficient"])
        self.assertEqual(response.json()["review_status"], "pending")

    def test_malformed_security_result_fails_closed(self):
        self.rag.return_value["security"]["blocked"] = "false"
        self.assertEqual(self.generate().status_code, 503)
        self.assertEqual(self.count(ResponseDraft), 0)

    def test_draft_transaction_rolls_back(self):
        with patch.object(review_routes, "project_summary", side_effect=RuntimeError(SECRET)):
            response = self.generate()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(SECRET, response.text)
        self.assertEqual(self.count(ResponseDraft), 0)

    def test_review_transaction_rolls_back(self):
        draft_id = self.draft_id()
        with patch.object(review_routes, "project_review", side_effect=RuntimeError(SECRET)):
            response = self.approve(draft_id)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(SECRET, response.text)
        self.assertEqual(self.count(DraftReview), 0)
        self.assertEqual(self.client.get(REVIEW).json()["total"], 1)

    def test_missing_draft_and_pagination_bounds(self):
        draft_id = uuid4()
        self.assertEqual(self.client.get(f"{REVIEW}/{draft_id}").status_code, 404)
        self.assertEqual(self.client.get(REVIEW, params={"page_size": 101}).status_code, 422)

    def test_pending_queue_pagination(self):
        self.draft_id()
        with self.factory.begin() as db:
            msg = TicketMessage(ticket=Ticket(), content="Synthetic second ticket")
            db.add(ResponseDraft(message=msg, answer="Second draft", citations=[]))
        first = self.client.get(REVIEW, params={"page_size": 1}).json()
        second = self.client.get(REVIEW, params={"page_size": 1, "page": 2}).json()
        self.assertEqual(first["total"], 2)
        self.assertEqual(first["total_pages"], 2)
        self.assertNotEqual(first["items"][0]["id"], second["items"][0]["id"])


if __name__ == "__main__":
    unittest.main()
