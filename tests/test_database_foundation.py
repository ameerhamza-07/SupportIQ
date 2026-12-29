"""SQLite constraint/transaction tests and offline PostgreSQL DDL compilation."""
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine, event, func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateTable

from backend.database.models import Base, Ticket, TicketMessage, ResponseDraft, DraftReview
from backend.database.session import load_database_url, make_session_factory


class DatabaseFoundationTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite+pysqlite:///:memory:", hide_parameters=True)
        self.addCleanup(self.engine.dispose)

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(dbapi_connection, _):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.factory = make_session_factory(self.engine)

    def create_draft(self):
        with self.factory.begin() as session:
            ticket = Ticket()
            message = TicketMessage(ticket=ticket, content="Where is my order?")
            draft = ResponseDraft(message=message, answer="Internal draft", citations=["S1"])
            session.add(draft)
            session.flush()
            return ticket.id, message.id, draft.id

    def test_schema_tables(self):
        self.assertEqual(set(Base.metadata.tables),
                         {"tickets", "ticket_messages", "response_drafts", "draft_reviews"})

    def test_ticket_defaults_manual_only(self):
        ticket_id, _, _ = self.create_draft()
        with self.factory() as session:
            ticket = session.get(Ticket, ticket_id)
            self.assertEqual(ticket.status, "open")
            self.assertTrue(ticket.requires_human_review)
            self.assertFalse(ticket.automatic_response_allowed)

    def test_relationships_and_pending_review(self):
        ticket_id, message_id, draft_id = self.create_draft()
        with self.factory() as session:
            ticket = session.get(Ticket, ticket_id)
            self.assertEqual(ticket.messages[0].id, message_id)
            draft = ticket.messages[0].drafts[0]
            self.assertEqual(draft.id, draft_id)
            self.assertEqual(draft.citations, ["S1"])
            self.assertIsNone(draft.review)

    def test_transaction_rolls_back(self):
        with self.assertRaises(RuntimeError):
            with self.factory.begin() as session:
                session.add(Ticket())
                session.flush()
                raise RuntimeError("synthetic failure")
        with self.factory() as session:
            self.assertEqual(session.scalar(select(func.count()).select_from(Ticket)), 0)

    def test_foreign_key_rejects_orphan_message(self):
        with self.assertRaises(IntegrityError):
            with self.factory.begin() as session:
                session.add(TicketMessage(ticket_id=uuid4(), content="Synthetic"))

    def test_invalid_confidence_rejected(self):
        with self.assertRaises(IntegrityError):
            with self.factory.begin() as session:
                session.add(Ticket(confidence=1.1))

    def test_auto_response_cannot_be_enabled(self):
        for values in ({"automatic_response_allowed": True},
                       {"requires_human_review": False}):
            with self.subTest(values=values):
                with self.assertRaises(IntegrityError):
                    with self.factory.begin() as session:
                        session.add(Ticket(**values))

    def test_empty_message_rejected(self):
        ticket_id, _, _ = self.create_draft()
        with self.assertRaises(IntegrityError):
            with self.factory.begin() as session:
                session.add(TicketMessage(ticket_id=ticket_id, content="   "))

    def test_approval_requires_final_text(self):
        _, _, draft_id = self.create_draft()
        with self.assertRaises(IntegrityError):
            with self.factory.begin() as session:
                session.add(DraftReview(draft_id=draft_id, reviewer="fixture-agent",
                                        decision="approved"))

    def test_rejection_cannot_store_approved_text(self):
        _, _, draft_id = self.create_draft()
        with self.assertRaises(IntegrityError):
            with self.factory.begin() as session:
                session.add(DraftReview(draft_id=draft_id, reviewer="fixture-agent",
                                        decision="rejected", approved_text="Not allowed"))

    def test_one_review_per_draft(self):
        _, _, draft_id = self.create_draft()
        with self.factory.begin() as session:
            session.add(DraftReview(draft_id=draft_id, reviewer="fixture-agent",
                                    decision="approved", approved_text="Reviewed answer"))
        with self.assertRaises(IntegrityError):
            with self.factory.begin() as session:
                session.add(DraftReview(draft_id=draft_id, reviewer="fixture-agent",
                                        decision="rejected"))

    def test_ticket_deletion_restricted(self):
        ticket_id, _, _ = self.create_draft()
        with self.assertRaises(IntegrityError):
            with self.factory.begin() as session:
                session.delete(session.get(Ticket, ticket_id))

    def test_postgresql_ddl_compiles(self):
        for table in Base.metadata.sorted_tables:
            ddl = str(CreateTable(table).compile(dialect=postgresql.dialect()))
            self.assertIn("CREATE TABLE", ddl)
            self.assertIn("UUID", ddl)


class SettingsTests(unittest.TestCase):
    def test_url_escapes_password_and_hides_repr(self):
        with tempfile.TemporaryDirectory() as temp:
            url = load_database_url(Path(temp) / ".env", {
                "SUPPORTIQ_DB_PASSWORD": "fixture@:/#secret",
            })
        self.assertEqual(url.drivername, "postgresql+psycopg")
        self.assertEqual(url.password, "fixture@:/#secret")
        self.assertNotIn("fixture", str(url))

    def test_missing_password_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                load_database_url(Path(temp) / ".env", {})


if __name__ == "__main__":
    unittest.main()
