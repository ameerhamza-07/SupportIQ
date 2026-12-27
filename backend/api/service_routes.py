"""HTTP boundary for the AI services. Local development only until Stage 8.3."""
import logging

from fastapi import APIRouter, Depends, HTTPException

from backend.api import ai_services
from backend.api.schemas import TicketRequest
from backend.api.security import require_agent, require_support_access
from backend.api.service_schemas import (
    CustomerSupportResponse,
    TicketAnalysisResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["AI support"])

REVIEW_MESSAGE = "Human review is required before a support answer can be provided."
SECURITY_MESSAGE = (
    "We are unable to process this request automatically. Please contact "
    "customer support and avoid sharing passwords, OTPs or payment credentials."
)


def input_is_blocked(query: str) -> bool:
    decision = ai_services.screen_query(query)
    if not isinstance(decision, dict) or type(decision.get("blocked")) is not bool:
        raise ValueError("Invalid security decision")
    return decision["blocked"]


def review_response(blocked: bool = False) -> CustomerSupportResponse:
    # Never forward arbitrary message text (even from the customer view).
    # No review queue exists in this lesson, so do not promise one.
    return CustomerSupportResponse(
        status="security_review_required" if blocked else "human_review_required",
        message=SECURITY_MESSAGE if blocked else REVIEW_MESSAGE,
    )


def unavailable() -> HTTPException:
    # No raw service exceptions or user text in application logs or responses.
    logger.warning("AI service operation unavailable")
    return HTTPException(status_code=503, detail="Support service unavailable.")


@router.post("/tickets/analyze", response_model=TicketAnalysisResponse,
             dependencies=[Depends(require_agent)])
def analyze_ticket(request: TicketRequest) -> TicketAnalysisResponse:
    try:
        if input_is_blocked(request.query):
            return TicketAnalysisResponse(status="security_review_required")

        result = ai_services.analyze_query(request.query)
        if not isinstance(result, dict):
            raise ValueError("Invalid analysis result")

        # Explicit projection: do not pass through the entire service dictionary.
        # Label literals and numeric bounds reject unexpected free text.
        return TicketAnalysisResponse(
            status="analyzed",
            intent=result["intent"],
            category=result["category"],
            confidence=result["confidence"],
            priority=result["priority"],
            sentiment=result["sentiment"],
            sla_minutes=result["sla_minutes"],
        )
    except Exception:
        raise unavailable() from None


@router.post("/support/respond", response_model=CustomerSupportResponse,
             dependencies=[Depends(require_support_access)])
def respond_to_customer(request: TicketRequest) -> CustomerSupportResponse:
    try:
        if input_is_blocked(request.query):
            return review_response(blocked=True)

        # This is the only RAG call. It already includes upstream intelligence,
        # retrieval, conditional generation, grounding and response guardrails.
        result = ai_services.run_support_pipeline(request.query)
        if not isinstance(result, dict):
            raise ValueError("Invalid RAG result")
        if (result.get("requires_human_review") is not True
                or result.get("automatic_response_allowed") is not False):
            raise ValueError("Review policy mismatch")

        view = ai_services.customer_view(result)
        if not isinstance(view, dict) or view.get("approved") is not False:
            raise ValueError("Unexpected customer approval")
        if view.get("citations") != []:
            raise ValueError("Unexpected customer citations")

        blocked = result.get("status") == "security_blocked"
        # The safe view must agree with the manual-only contract. Even if its
        # message has been altered, only the fixed public acknowledgment leaves.
        return review_response(blocked=blocked)
    except Exception:
        raise unavailable() from None
