"""Explicit agent-only projections; approved text is separate from AI text."""
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import StrictBool, StringConstraints, model_validator

from backend.api.schemas import APIModel

Decision = Literal["approved", "rejected"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)]


class ReviewRequest(APIModel):
    decision: Decision
    approved_text: Text | None = None
    # Explicit confirmation that the agent checked facts, safety and relevance.
    verified: StrictBool | None = None

    @model_validator(mode="after")
    def check_decision(self):
        if self.decision == "approved":
            if self.approved_text is None or self.verified is not True:
                raise ValueError("Explicit verified approved text is required.")
        elif self.approved_text is not None or self.verified is not None:
            raise ValueError("Do not provide approved text on rejection.")
        return self


class ReviewRecord(APIModel):
    id: UUID
    draft_id: UUID
    decision: Decision
    reviewer: str
    reviewed_at: datetime


class DraftSummary(APIModel):
    id: UUID
    message_id: UUID
    ticket_id: UUID
    created_at: datetime
    evidence_sufficient: bool
    grounding_status: str
    review_status: Literal["pending", "approved", "rejected"]
    requires_human_review: Literal[True] = True
    automatic_response_allowed: Literal[False] = False


class DraftDetail(DraftSummary):
    answer: str
    citations: list[str]
    review: ReviewRecord | None = None


class DraftPage(APIModel):
    items: list[DraftSummary]
    page: int
    page_size: int
    total: int
    total_pages: int


class ApprovedResponse(APIModel):
    draft_id: UUID
    message: str
    review_id: UUID
    reviewed_at: datetime
    approved: Literal[True] = True
    automatic_response_allowed: Literal[False] = False
