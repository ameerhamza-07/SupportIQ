"""Agent-only persistence contracts; no draft or review relationship."""
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from backend.api.schemas import APIModel
from pydantic import Field

from backend.api.service_schemas import Intent, Category, Probability, Priority, Sentiment


TicketStatus = Literal["open", "resolved"]


class TicketStatusRequest(APIModel):
    status: TicketStatus


class StoredTicket(APIModel):
    status: TicketStatus
    intent: Intent | None = None
    category: Category | None = None
    confidence: Probability | None = None
    priority: Priority | None = None
    sentiment: Sentiment | None = None
    sla_minutes: Annotated[int, Field(gt=0)] | None = None
    requires_human_review: Literal[True] = True
    automatic_response_allowed: Literal[False] = False
    id: UUID
    created_at: datetime


class StoredMessage(APIModel):
    id: UUID
    ticket_id: UUID
    content: str
    created_at: datetime


class TicketPage(APIModel):
    items: list[StoredTicket]
    page: int
    page_size: int
    total: int
    total_pages: int


class MessagePage(APIModel):
    items: list[StoredMessage]
    page: int
    page_size: int
    total: int
    total_pages: int
