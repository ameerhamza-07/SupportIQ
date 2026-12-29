"""Offline HTTP + repository integration; no provider or local model calls."""
import unittest
from uuid import uuid4
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.pool import StaticPool

from backend.api import ai_services, ticket_routes
from backend.api.main import create_app
from backend.api.security import APISettings
from backend.database.models import Base, Ticket, TicketMessage, ResponseDraft, DraftReview
from backend.database.session import get_db_session, make_session_factory

AGENT = {"X-API-Key": "a" * 43}
CUSTOMER = {"X-API-Key": "c" * 43}
URL = "/api/v1/tickets"
QUERY = "My payment failed but money was deducted."
MARKER = "synthetic-private-draft"
ANALYSIS = {
    "intent": "payment_issue", "category": "PAYMENT", "confidence": 0.85,
    "priority": "Critical", "sentiment": "Negative", "sla_minutes": 15,
    "requires_human_review": False, "automatic_response_allowed": True,
    "private": MARKER,
}


class TicketPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://", poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )
        self.addCleanup(self.engine.dispose)

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")

        Base.metadata.create_all(self.engine)
        self.factory = make_session_factory(self.engine)
        self.app = create_app(APISettings(
            agent_key=AGENT["X-API-Key"], customer_key=CUSTOMER["X-API-Key"],
            requests_per_minute=100,
        ))
        self.db_calls = 0

        def override():
            self.db_calls += 1
            with self.factory() as session:
                yield session

        self.app.dependency_overrides[get_db_session] = override
        self.client = TestClient(self.app, headers=AGENT)
        self.addCleanup(self.client.close)
        self.screen = self.stub("screen_query", {"blocked": False})
        self.analyze = self.stub("analyze_query", ANALYSIS.copy())
        self.rag = self.stub("run_support_pipeline", {})
        self.addCleanup(self.rag.assert_not_called)

    def stub(self, name, result):
        patcher = patch.object(ai_services, name, return_value=result)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def create(self, query=QUERY):
        return self.client.post(URL, json={"query": query})

    def ticket_id(self):
        response = self.create()
        self.assertEqual(response.status_code, 201)
        return response.json()["id"]

    def count(self, model):
        with self.factory() as session:
            return session.scalar(select(func.count()).select_from(model))

    def test_create_persists_ticket_and_initial_message(self):
        response = self.create("  " + QUERY + "  ")
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertEqual(body["status"], "open")
        self.assertEqual(body["intent"], "payment_issue")
        self.assertTrue(body["requires_human_review"])
        self.assertFalse(body["automatic_response_allowed"])
        self.assertNotIn(MARKER, response.text)
        self.assertEqual(self.count(Ticket), 1)
        self.assertEqual(self.count(TicketMessage), 1)
        self.assertEqual(self.count(ResponseDraft), 0)
        self.screen.assert_called_once_with(QUERY)
        self.analyze.assert_called_once_with(QUERY)

    def test_get_reads_committed_ticket(self):
        ticket_id = self.ticket_id()
        response = self.client.get(f"{URL}/{ticket_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["id"], ticket_id)

    def test_messages_read_initial_text(self):
        ticket_id = self.ticket_id()
        body = self.client.get(f"{URL}/{ticket_id}/messages").json()
        self.assertEqual(body["total"], 1)
        self.assertEqual(body["items"][0]["content"], QUERY)

    def test_append_message_without_repeat_analysis(self):
        ticket_id = self.ticket_id()
        response = self.client.post(f"{URL}/{ticket_id}/messages",
                                    json={"query": "Still waiting for assistance."})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["ticket_id"], ticket_id)
        self.assertEqual(self.count(TicketMessage), 2)
        self.assertEqual(self.analyze.call_count, 1)

    def test_close_and_reopen(self):
        ticket_id = self.ticket_id()
        endpoint = f"{URL}/{ticket_id}/status"
        for status in ("resolved", "open"):
            response = self.client.post(endpoint, json={"status": status})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], status)
            self.assertTrue(response.json()["requires_human_review"])
            self.assertFalse(response.json()["automatic_response_allowed"])
        self.assertEqual(self.count(DraftReview), 0)

    def test_closed_ticket_rejects_append(self):
        ticket_id = self.ticket_id()
        self.client.post(f"{URL}/{ticket_id}/status", json={"status": "resolved"})
        response = self.client.post(f"{URL}/{ticket_id}/messages", json={"query": QUERY})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.count(TicketMessage), 1)

    def test_pagination_and_stable_order(self):
        ids = {self.ticket_id() for _ in range(3)}
        first = self.client.get(URL, params={"page_size": 2}).json()
        second = self.client.get(URL, params={"page": 2, "page_size": 2}).json()
        self.assertEqual(first["total"], 3)
        self.assertEqual(first["total_pages"], 2)
        a = {row["id"] for row in first["items"]}
        b = {row["id"] for row in second["items"]}
        self.assertFalse(a & b)
        self.assertEqual(a | b, ids)

    def test_filter_status(self):
        first, second = self.ticket_id(), self.ticket_id()
        self.client.post(f"{URL}/{first}/status", json={"status": "resolved"})
        body = self.client.get(URL, params={"status": "open"}).json()
        self.assertEqual([item["id"] for item in body["items"]], [second])
        self.assertEqual(body["total"], 1)

    def test_empty_page(self):
        body = self.client.get(URL).json()
        self.assertEqual(body["items"], [])
        self.assertEqual(body["total_pages"], 0)

    def test_message_pagination(self):
        ticket_id = self.ticket_id()
        endpoint = f"{URL}/{ticket_id}/messages"
        self.client.post(endpoint, json={"query": "Follow up"})
        a = self.client.get(endpoint, params={"page_size": 1}).json()
        b = self.client.get(endpoint, params={"page_size": 1, "page": 2}).json()
        self.assertEqual(a["total"], 2)
        self.assertNotEqual(a["items"][0]["id"], b["items"][0]["id"])

    def test_missing_ticket(self):
        endpoint = f"{URL}/{uuid4()}"
        for response in (self.client.get(endpoint),
                         self.client.get(endpoint + "/messages"),
                         self.client.post(endpoint + "/messages", json={"query": QUERY}),
                         self.client.post(endpoint + "/status", json={"status": "open"})):
            self.assertEqual(response.status_code, 404)

    def test_authentication_and_customer_denial_all_routes(self):
        endpoint = f"{URL}/{uuid4()}"
        calls = [("GET", URL, None), ("POST", URL, {"query": QUERY}),
                 ("GET", endpoint, None), ("GET", endpoint + "/messages", None),
                 ("POST", endpoint + "/messages", {"query": QUERY}),
                 ("POST", endpoint + "/status", {"status": "open"})]
        with TestClient(self.app) as external:
            for method, route, payload in calls:
                options = {} if payload is None else {"json": payload}
                self.assertEqual(external.request(method, route, **options).status_code, 401)
                self.assertEqual(external.request(method, route, headers=CUSTOMER,
                                                  **options).status_code, 403)
        self.assertEqual(self.db_calls, 0)
        self.screen.assert_not_called()

    def test_input_bounds_and_no_client_approval(self):
        for payload in ({"query": " "}, {"query": QUERY, "approved": True},
                        {"query": 1}, {"query": "x" * 10001}):
            self.assertEqual(self.client.post(URL, json=payload).status_code, 422)
        for params in ({"page": 0}, {"page_size": 101}, {"status": "deleted"}):
            self.assertEqual(self.client.get(URL, params=params).status_code, 422)
        self.assertEqual(self.client.get(URL + "/not-a-uuid").status_code, 422)
        self.assertEqual(self.client.post(f"{URL}/{uuid4()}/status",
                                        json={"status": "approved"}).status_code, 422)
        self.assertEqual(self.count(Ticket), 0)
        self.analyze.assert_not_called()

    def test_blocked_creation_stores_nothing(self):
        self.screen.return_value = {"blocked": True, "reasons": [MARKER]}
        response = self.create(MARKER)
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(MARKER, response.text)
        self.assertEqual(self.count(Ticket), 0)
        self.assertEqual(self.count(TicketMessage), 0)
        self.analyze.assert_not_called()

    def test_blocked_append_stores_nothing(self):
        ticket_id = self.ticket_id()
        self.screen.return_value = {"blocked": True}
        response = self.client.post(f"{URL}/{ticket_id}/messages", json={"query": MARKER})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.count(TicketMessage), 1)

    def test_invalid_analysis_fails_closed(self):
        self.analyze.return_value = {**ANALYSIS, "confidence": float("nan")}
        response = self.create()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(self.count(Ticket), 0)

    def test_transaction_rollback_and_sanitized_error(self):
        # Trigger after both ticket and message are flushed but before commit.
        with patch.object(ticket_routes, "project_ticket", side_effect=RuntimeError(MARKER)):
            response = self.create()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(MARKER, response.text)
        self.assertEqual(self.count(Ticket), 0)
        self.assertEqual(self.count(TicketMessage), 0)

    def test_private_draft_never_exposed(self):
        ticket_id = self.ticket_id()
        with self.factory.begin() as session:
            message = session.scalar(select(TicketMessage))
            session.add(ResponseDraft(message_id=message.id, answer=MARKER, citations=["S1"]))
        for path in (URL, f"{URL}/{ticket_id}", f"{URL}/{ticket_id}/messages"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertNotIn(MARKER, response.text)
            self.assertNotIn('"citations"', response.text)
            self.assertNotIn('"drafts"', response.text)

    def test_security_failure_is_sanitized(self):
        self.screen.return_value = {"blocked": "false"}
        response = self.create()
        self.assertEqual(response.status_code, 503)
        self.analyze.assert_not_called()
        self.assertEqual(self.count(Ticket), 0)

    def test_openapi_agent_key_required(self):
        spec = self.client.get("/openapi.json").json()
        for path, methods in spec["paths"].items():
            if path.startswith(URL):
                for operation in methods.values():
                    self.assertIn({"SupportIQKey": []}, operation["security"])


if __name__ == "__main__":
    unittest.main()
