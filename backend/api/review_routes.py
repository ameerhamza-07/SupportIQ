"""Authenticated agent workflow. No automatic release or customer access."""
import logging
from contextlib import contextmanager
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.exc import IntegrityError

from backend.api.security import require_agent
from backend.api.ticket_routes import Db, Page, PageSize, page_metadata
from backend.api.review_schemas import (
    DraftSummary, DraftDetail, DraftPage, ReviewRequest, ReviewRecord, ApprovedResponse,
)
from backend.api import review_service
from backend.database.ticket_repository import TicketClosed, TicketNotFound
from backend.database.review_repository import (
    ReviewRepository, DraftNotFound, AlreadyReviewed, NotApproved,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Human review"],
                   dependencies=[Depends(require_agent)])


@contextmanager
def review_operation():
    try:
        yield
    except (TicketNotFound, DraftNotFound):
        raise HTTPException(404, "Ticket, message or draft not found.") from None
    except TicketClosed:
        raise HTTPException(409, "Reopen the ticket before generating a draft.") from None
    except AlreadyReviewed:
        raise HTTPException(409, "Draft already reviewed.") from None
    except NotApproved:
        raise HTTPException(409, "No approved response available.") from None
    except review_service.UnsafeReviewText:
        raise HTTPException(422, "Text cannot be processed safely.") from None
    except review_service.NoDraftAvailable:
        raise HTTPException(409, "No AI draft available; human assistance required.") from None
    except IntegrityError as exc:
        if getattr(getattr(exc.orig, "diag", None), "constraint_name", None) == "uq_review_draft":
            raise HTTPException(409, "Draft already reviewed.") from None
        logger.warning("Review persistence unavailable")
        raise HTTPException(503, "Review service unavailable.") from None
    except Exception:
        logger.warning("Review operation unavailable")
        raise HTTPException(503, "Review service unavailable.") from None


def project_review(review):
    return ReviewRecord(id=review.id, draft_id=review.draft_id, decision=review.decision,
                        reviewer=review.reviewer, reviewed_at=review.reviewed_at)


def project_summary(draft, review):
    return DraftSummary(
        id=draft.id, message_id=draft.message_id, ticket_id=draft.message.ticket_id,
        created_at=draft.created_at, evidence_sufficient=draft.evidence_sufficient,
        grounding_status=draft.grounding_status,
        review_status="pending" if review is None else review.decision,
    )


def project_detail(draft, review):
    return DraftDetail(**project_summary(draft, review).model_dump(),
                       answer=draft.answer, citations=draft.citations,
                       review=None if review is None else project_review(review))


@router.post("/tickets/{ticket_id}/messages/{message_id}/drafts",
             response_model=DraftSummary, status_code=201,
             responses={200: {"model": DraftSummary}})
def generate_draft(ticket_id: UUID, message_id: UUID, response: Response, db: Db):
    with review_operation():
        repo = ReviewRepository(db)
        with db.begin():
            message = repo.message(ticket_id, message_id)
            existing = repo.existing(message.id)
            if existing is not None:
                response.status_code = 200
                return project_summary(existing, repo.review_for(existing.id))
            query = message.content
        # No transaction / row lock held during model inference and networking.
        payload = review_service.generate_draft_payload(query)
        with db.begin():
            draft, created = repo.create_if_absent(ticket_id, message_id, payload)
            output = project_summary(draft, repo.review_for(draft.id))
        response.status_code = 201 if created else 200
        return output


@router.get("/reviews", response_model=DraftPage)
def pending_reviews(db: Db, page: Page = 1, page_size: PageSize = 20):
    with review_operation(), db.begin():
        drafts, total = ReviewRepository(db).pending(page, page_size)
        return DraftPage(items=[project_summary(draft, None) for draft in drafts],
                         **page_metadata(page, page_size, total))


@router.get("/reviews/{draft_id}", response_model=DraftDetail)
def review_detail(draft_id: UUID, db: Db):
    with review_operation(), db.begin():
        repo = ReviewRepository(db)
        return project_detail(repo.get(draft_id), repo.review_for(draft_id))


@router.post("/reviews/{draft_id}/decision", response_model=ReviewRecord, status_code=201)
def decide_review(draft_id: UUID, request: ReviewRequest, db: Db,
                  role: str = Depends(require_agent)):
    with review_operation():
        if request.approved_text is not None:
            review_service.validate_review_text(request.approved_text)
        with db.begin():
            review = ReviewRepository(db).decide(
                draft_id, request.decision, request.approved_text, role
            )
            output = project_review(review)
        return output


@router.get("/reviews/{draft_id}/approved-response", response_model=ApprovedResponse)
def approved_response(draft_id: UUID, db: Db):
    with review_operation(), db.begin():
        review = ReviewRepository(db).approved(draft_id)
        # Recheck current guardrails on released text. No generated draft is read out.
        review_service.validate_review_text(review.approved_text)
        return ApprovedResponse(draft_id=review.draft_id, message=review.approved_text,
                                review_id=review.id, reviewed_at=review.reviewed_at)
