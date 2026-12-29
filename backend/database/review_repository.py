"""Draft storage and one immutable review decision per draft."""
from uuid import UUID

from sqlalchemy import exists, func, select
from sqlalchemy.orm import Session

from backend.database.models import Ticket, TicketMessage, ResponseDraft, DraftReview
from backend.database.ticket_repository import TicketRepository, TicketClosed, TicketNotFound


class DraftNotFound(Exception):
    pass


class AlreadyReviewed(Exception):
    pass


class NotApproved(Exception):
    pass


class ReviewRepository:
    def __init__(self, session: Session):
        self.session = session

    def message(self, ticket_id, message_id, *, lock=False):
        ticket = TicketRepository(self.session).get(ticket_id, lock=lock)
        if ticket.status != "open":
            raise TicketClosed()
        message = self.session.scalar(select(TicketMessage).where(
            TicketMessage.id == message_id, TicketMessage.ticket_id == ticket.id
        ))
        if message is None:
            raise TicketNotFound()
        return message

    def existing(self, message_id):
        return self.session.scalar(select(ResponseDraft).where(
            ResponseDraft.message_id == message_id
        ).order_by(ResponseDraft.created_at, ResponseDraft.id).limit(1))

    def create_if_absent(self, ticket_id, message_id, payload):
        # All draft writers use the same ticket row lock. Recheck after inference.
        self.message(ticket_id, message_id, lock=True)
        existing = self.existing(message_id)
        if existing is not None:
            return existing, False
        draft = ResponseDraft(message_id=message_id, **payload)
        self.session.add(draft)
        self.session.flush()
        return draft, True

    def get(self, draft_id: UUID, *, lock=False):
        statement = select(ResponseDraft).where(ResponseDraft.id == draft_id)
        if lock:
            statement = statement.with_for_update()
        draft = self.session.scalar(statement)
        if draft is None:
            raise DraftNotFound()
        return draft

    def review_for(self, draft_id):
        return self.session.scalar(select(DraftReview).where(DraftReview.draft_id == draft_id))

    def pending(self, page, page_size):
        condition = ~exists().where(DraftReview.draft_id == ResponseDraft.id)
        total = self.session.scalar(select(func.count()).select_from(ResponseDraft).where(condition))
        drafts = self.session.scalars(select(ResponseDraft).where(condition)
            .order_by(ResponseDraft.created_at, ResponseDraft.id)
            .offset((page - 1) * page_size).limit(page_size)).all()
        return drafts, total

    def decide(self, draft_id, decision, approved_text, reviewer):
        # Lock the draft; the UNIQUE(draft_id) constraint is the final backstop.
        draft = self.get(draft_id, lock=True)
        if self.review_for(draft.id) is not None:
            raise AlreadyReviewed()
        if decision not in {"approved", "rejected"}:
            raise ValueError("Invalid review decision.")
        if decision == "approved":
            if not isinstance(approved_text, str) or not approved_text.strip():
                raise ValueError("Approved text required.")
        elif approved_text is not None:
            raise ValueError("Rejected drafts cannot have approved text.")
        review = DraftReview(draft_id=draft.id, decision=decision,
                             reviewer=reviewer, approved_text=approved_text)
        self.session.add(review)
        self.session.flush()
        return review

    def approved(self, draft_id):
        self.get(draft_id)
        review = self.review_for(draft_id)
        if review is None or review.decision != "approved" or not review.approved_text:
            raise NotApproved()
        return review
