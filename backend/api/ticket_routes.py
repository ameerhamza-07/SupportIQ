"""Persistent agent-only endpoints. No RAG generation or publication."""
import logging
from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.api import ai_services
from backend.api.schemas import TicketRequest
from backend.api.security import require_agent
from backend.api.service_routes import input_is_blocked
from backend.api.service_schemas import TicketAnalysisResponse
from backend.api.ticket_schemas import (
    StoredTicket, StoredMessage, TicketPage, MessagePage,
    TicketStatus, TicketStatusRequest,
)
from backend.database.session import get_db_session
from backend.database.ticket_repository import (
    ANALYSIS_FIELDS, TicketRepository, TicketNotFound, TicketClosed,
)

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/v1/tickets", tags=["Ticket management"],
    dependencies=[Depends(require_agent)],
)
Db = Annotated[Session, Depends(get_db_session)]
Page = Annotated[int, Query(ge=1, le=10000)]
PageSize = Annotated[int, Query(ge=1, le=100)]


class UnsafeMessage(Exception):
    pass


@contextmanager
def safe_operation():
    try:
        yield
    except UnsafeMessage:
        raise HTTPException(422, "Message cannot be stored. Contact support securely.") from None
    except TicketNotFound:
        raise HTTPException(404, "Ticket not found.") from None
    except TicketClosed:
        raise HTTPException(409, "Reopen the ticket before adding a message.") from None
    except Exception:
        logger.warning("Ticket operation unavailable")
        raise HTTPException(503, "Ticket service unavailable.") from None


def screen(query: str):
    # Block suspicious or credential-containing text before storing it.
    if input_is_blocked(query):
        raise UnsafeMessage()


def project_ticket(ticket):
    return StoredTicket(
        id=ticket.id, status=ticket.status, created_at=ticket.created_at,
        **{key: getattr(ticket, key) for key in ANALYSIS_FIELDS},
        requires_human_review=ticket.requires_human_review,
        automatic_response_allowed=ticket.automatic_response_allowed,
    )


def project_message(message):
    return StoredMessage(
        id=message.id, ticket_id=message.ticket_id, content=message.content,
        created_at=message.created_at,
    )


def page_metadata(page, page_size, total):
    return dict(page=page, page_size=page_size, total=total,
                total_pages=(total + page_size - 1) // page_size)


@router.post("", response_model=StoredTicket, status_code=201)
def create_ticket(request: TicketRequest, db: Db):
    with safe_operation():
        screen(request.query)
        # Only local ticket analysis. No RAG or Gemini. No DB transaction
        # is held during model execution.
        result = ai_services.analyze_query(request.query)
        if not isinstance(result, dict):
            raise ValueError("Invalid analysis.")
        analysis = TicketAnalysisResponse(
            status="analyzed", **{key: result[key] for key in ANALYSIS_FIELDS}
        ).model_dump()
        with db.begin():
            ticket = TicketRepository(db).create(request.query, analysis)
            output = project_ticket(ticket)
        # Commit succeeds before the 201 acknowledgment is returned.
        return output


@router.get("", response_model=TicketPage)
def list_tickets(db: Db, page: Page = 1, page_size: PageSize = 20,
                 status: TicketStatus | None = None):
    with safe_operation(), db.begin():
        rows, total = TicketRepository(db).list(page, page_size, status)
        return TicketPage(items=[project_ticket(row) for row in rows],
                          **page_metadata(page, page_size, total))


@router.get("/{ticket_id}", response_model=StoredTicket)
def get_ticket(ticket_id: UUID, db: Db):
    with safe_operation(), db.begin():
        return project_ticket(TicketRepository(db).get(ticket_id))


@router.post("/{ticket_id}/messages", response_model=StoredMessage, status_code=201)
def add_message(ticket_id: UUID, request: TicketRequest, db: Db):
    with safe_operation():
        screen(request.query)
        with db.begin():
            message = TicketRepository(db).append_message(ticket_id, request.query)
            output = project_message(message)
        return output


@router.get("/{ticket_id}/messages", response_model=MessagePage)
def list_messages(ticket_id: UUID, db: Db, page: Page = 1, page_size: PageSize = 20):
    with safe_operation(), db.begin():
        rows, total = TicketRepository(db).list_messages(ticket_id, page, page_size)
        return MessagePage(items=[project_message(row) for row in rows],
                           **page_metadata(page, page_size, total))


@router.post("/{ticket_id}/status", response_model=StoredTicket)
def change_status(ticket_id: UUID, request: TicketStatusRequest, db: Db):
    # "Resolved" is an agent workflow state, never an approval or send action.
    with safe_operation(), db.begin():
        return project_ticket(TicketRepository(db).set_status(ticket_id, request.status))
