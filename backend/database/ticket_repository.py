"""Transactional ticket operations; the caller owns commit and rollback."""
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database.models import Ticket, TicketMessage

ANALYSIS_FIELDS = ("intent", "category", "confidence", "priority",
                   "sentiment", "sla_minutes")


class TicketNotFound(Exception):
    pass


class TicketClosed(Exception):
    pass


class TicketRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(self, content: str, analysis: dict) -> Ticket:
        ticket = Ticket(**{key: analysis[key] for key in ANALYSIS_FIELDS})
        self.session.add(TicketMessage(ticket=ticket, content=content))
        self.session.flush()
        return ticket

    def get(self, ticket_id: UUID, *, lock: bool = False) -> Ticket:
        statement = select(Ticket).where(Ticket.id == ticket_id)
        if lock:
            statement = statement.with_for_update()
        ticket = self.session.scalar(statement)
        if ticket is None:
            raise TicketNotFound()
        return ticket

    def list(self, page: int, page_size: int, status: str | None = None):
        statement = select(Ticket)
        count = select(func.count()).select_from(Ticket)
        if status is not None:
            statement = statement.where(Ticket.status == status)
            count = count.where(Ticket.status == status)
        total = self.session.scalar(count)
        rows = self.session.scalars(
            statement.order_by(Ticket.created_at.desc(), Ticket.id.desc())
            .offset((page - 1) * page_size).limit(page_size)
        ).all()
        return rows, total

    def append_message(self, ticket_id: UUID, content: str) -> TicketMessage:
        # Serialize status changes and writes for the same ticket in PostgreSQL.
        ticket = self.get(ticket_id, lock=True)
        if ticket.status != "open":
            raise TicketClosed()
        message = TicketMessage(ticket_id=ticket.id, content=content)
        self.session.add(message)
        self.session.flush()
        return message

    def list_messages(self, ticket_id: UUID, page: int, page_size: int):
        self.get(ticket_id)
        condition = TicketMessage.ticket_id == ticket_id
        total = self.session.scalar(
            select(func.count()).select_from(TicketMessage).where(condition)
        )
        rows = self.session.scalars(
            select(TicketMessage).where(condition)
            .order_by(TicketMessage.created_at, TicketMessage.id)
            .offset((page - 1) * page_size).limit(page_size)
        ).all()
        return rows, total

    def set_status(self, ticket_id: UUID, status: str) -> Ticket:
        if status not in {"open", "resolved"}:
            raise ValueError("Invalid ticket status.")
        ticket = self.get(ticket_id, lock=True)
        ticket.status = status
        self.session.flush()
        return ticket
