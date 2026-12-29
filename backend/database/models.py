"""SupportIQ's relational schema. Draft content is internal by design."""
from datetime import datetime
from typing import Optional
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer,
    JSON, String, Text, UniqueConstraint, Uuid, func, true, false,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (
        CheckConstraint("status IN ('open', 'resolved')", name="ck_ticket_status"),
        CheckConstraint("confidence IS NULL OR (confidence >= 0 AND confidence <= 1)",
                        name="ck_ticket_confidence"),
        CheckConstraint("priority IS NULL OR priority IN ('Low','Medium','High','Critical')",
                        name="ck_ticket_priority"),
        CheckConstraint("sla_minutes IS NULL OR sla_minutes > 0", name="ck_ticket_sla"),
        CheckConstraint("requires_human_review = true AND automatic_response_allowed = false",
                        name="ck_ticket_manual_only"),
        Index("ix_tickets_status_created", "status", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    status: Mapped[str] = mapped_column(String(16), nullable=False, server_default="open")
    intent: Mapped[str | None] = mapped_column(String(64))
    category: Mapped[str | None] = mapped_column(String(32))
    confidence: Mapped[float | None] = mapped_column(Float)
    priority: Mapped[str | None] = mapped_column(String(16))
    sentiment: Mapped[str | None] = mapped_column(String(16))
    sla_minutes: Mapped[int | None] = mapped_column(Integer)
    requires_human_review: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=true()
    )
    automatic_response_allowed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=false()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    messages: Mapped[list["TicketMessage"]] = relationship(
        back_populates="ticket", passive_deletes="all"
    )


class TicketMessage(Base):
    """Inbound customer message. Never stores unpublished drafts."""
    __tablename__ = "ticket_messages"
    __table_args__ = (
        CheckConstraint("length(trim(content)) BETWEEN 1 AND 10000",
                        name="ck_message_content"),
        Index("ix_messages_ticket_created", "ticket_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    ticket_id: Mapped[UUID] = mapped_column(
        ForeignKey("tickets.id", ondelete="RESTRICT"), nullable=False
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    ticket: Mapped[Ticket] = relationship(back_populates="messages")
    drafts: Mapped[list["ResponseDraft"]] = relationship(
        back_populates="message", passive_deletes="all"
    )


class ResponseDraft(Base):
    """Internal AI output; existence alone grants no publication permission."""
    __tablename__ = "response_drafts"
    __table_args__ = (
        CheckConstraint("length(trim(answer)) > 0", name="ck_draft_answer"),
        Index("ix_drafts_message_created", "message_id", "created_at"),
        Index("ix_drafts_created", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    message_id: Mapped[UUID] = mapped_column(
        ForeignKey("ticket_messages.id", ondelete="RESTRICT"), nullable=False
    )
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[str]] = mapped_column(JSON(none_as_null=True), default=list, nullable=False)
    evidence_sufficient: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=false()
    )
    grounding_status: Mapped[str] = mapped_column(
        String(32), nullable=False, server_default="not_evaluated"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    message: Mapped[TicketMessage] = relationship(back_populates="drafts")
    review: Mapped[Optional["DraftReview"]] = relationship(
        "DraftReview",
        back_populates="draft", passive_deletes="all", uselist=False
    )


class DraftReview(Base):
    """One terminal decision per draft; absent review means pending."""
    __tablename__ = "draft_reviews"
    __table_args__ = (
        UniqueConstraint("draft_id", name="uq_review_draft"),
        CheckConstraint("decision IN ('approved', 'rejected')", name="ck_review_decision"),
        CheckConstraint("length(trim(reviewer)) > 0", name="ck_review_reviewer"),
        CheckConstraint(
            "(decision = 'approved' AND approved_text IS NOT NULL "
            "AND length(trim(approved_text)) > 0) OR "
            "(decision = 'rejected' AND approved_text IS NULL)",
            name="ck_review_approved_text",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    draft_id: Mapped[UUID] = mapped_column(
        ForeignKey("response_drafts.id", ondelete="RESTRICT"), nullable=False
    )
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    reviewer: Mapped[str] = mapped_column(String(128), nullable=False)
    approved_text: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    draft: Mapped[ResponseDraft] = relationship(back_populates="review")
