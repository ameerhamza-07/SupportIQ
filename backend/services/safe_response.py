
from copy import deepcopy

from backend.services.response_schema import (
    SupportResponse
)

from backend.services.security_guardrails import (
    inspect_generated_response
)


SAFE_REVIEW_MESSAGE = (
    "Thank you for your request. "
    "A support team member needs to review "
    "your request before we can provide "
    "a confirmed answer."
)

SAFE_SECURITY_MESSAGE = (
    "We are unable to process this request "
    "automatically. Please contact customer "
    "support and avoid sharing passwords, "
    "OTPs or payment credentials."
)


def build_customer_response(
    security_blocked=False
):

    return {
        "message": (

            SAFE_SECURITY_MESSAGE

            if security_blocked

            else SAFE_REVIEW_MESSAGE
        ),

        "status": "pending_human_review",

        "approved": False,

        "citations": []
    }


def apply_response_guardrails(
    rag_result
):

    result = deepcopy(rag_result)

    response = SupportResponse.model_validate(
        result["response"]
    )

    output_security = inspect_generated_response(
        response.answer
    )

    previous_security = result.get(
        "security",
        {}
    )

    security_blocked = (

        previous_security.get("blocked", False)

        or output_security["blocked"]
    )

    security_reasons = list(
        dict.fromkeys(
            previous_security.get("reasons", [])
            + output_security["reasons"]
        )
    )

    result["security"] = {
        "blocked": security_blocked,
        "reasons": security_reasons
    }

    # Preserve review requirements.

    result["requires_human_review"] = True

    result["automatic_response_allowed"] = False

    result["review_reasons"] = list(
        dict.fromkeys(
            result.get("review_reasons", [])
            + security_reasons
            + ["human_approval_required"]
        )
    )

    result["response"][
        "requires_human_review"
    ] = True

    result["response"]["escalation_reason"] = (

        result["response"]["escalation_reason"]

        or "Human approval is required."
    )

    if security_blocked:

        # Do not retain detected sensitive output
        # in the normal agent-facing draft.

        result["response"]["answer"] = (
            SAFE_SECURITY_MESSAGE
        )

        result["response"]["citations"] = []

        result["response"][
            "evidence_sufficient"
        ] = False

        result["cited_sources"] = []

        result["response_status"] = (
            "security_review_required"
        )

        # Grounding details may contain the
        # original sensitive generated text.

        result.pop("grounding", None)

        result["validation"][
            "grounding_status"
        ] = "withheld_security"

        result["validation"][
            "evidence_sufficiency"
        ] = "not_established"

        result["validation"][
            "citation_membership"
        ] = "not_applicable"

    result["response"] = (
        SupportResponse.model_validate(
            result["response"]
        ).model_dump(mode="json")
    )

    result["customer_response"] = (
        build_customer_response(
            security_blocked=security_blocked
        )
    )

    return result


def get_customer_view(result):

    # Explicit allowlist of customer-visible fields.

    customer = result["customer_response"]

    return {
        "message": customer["message"],
        "status": customer["status"],
        "approved": customer["approved"],
        "citations": list(customer["citations"])
    }
