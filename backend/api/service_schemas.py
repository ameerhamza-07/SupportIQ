"""Allowlisted public API response contracts; no drafts or raw queries."""
from typing import Annotated, Literal

from pydantic import Field

from backend.api.schemas import APIModel


Intent = Literal[
    "cancel_order", "change_order", "change_shipping_address",
    "check_cancellation_fee", "check_invoice", "check_payment_methods",
    "check_refund_policy", "complaint", "contact_customer_service",
    "contact_human_agent", "create_account", "delete_account",
    "delivery_options", "delivery_period", "edit_account", "get_invoice",
    "get_refund", "newsletter_subscription", "payment_issue", "place_order",
    "recover_password", "registration_problems", "review",
    "set_up_shipping_address", "switch_account", "track_order", "track_refund",
]
Category = Literal[
    "ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
    "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION",
]
Priority = Literal["Low", "Medium", "High", "Critical"]
Sentiment = Literal["Positive", "Neutral", "Negative", "Unknown"]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class TicketAnalysisResponse(APIModel):
    status: Literal["analyzed", "security_review_required"]
    intent: Intent | None = None
    category: Category | None = None
    confidence: Probability | None = None
    priority: Priority | None = None
    sentiment: Sentiment | None = None
    sla_minutes: Annotated[int, Field(gt=0)] | None = None
    requires_human_review: Literal[True] = True
    automatic_response_allowed: Literal[False] = False


class CustomerSupportResponse(APIModel):
    status: Literal["human_review_required", "security_review_required"]
    message: Literal[
        "Human review is required before a support answer can be provided.",
        "We are unable to process this request automatically. Please contact "
        "customer support and avoid sharing passwords, OTPs or payment credentials.",
    ]
    approved: Literal[False] = False
    citations: Annotated[list[str], Field(max_length=0)] = Field(default_factory=list)
    requires_human_review: Literal[True] = True
    automatic_response_allowed: Literal[False] = False
    review_queued: Literal[False] = False
