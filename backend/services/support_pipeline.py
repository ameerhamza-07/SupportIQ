
from time import perf_counter

from backend.services.ticket_intelligence import (
    analyze_ticket
)

from backend.services.retrieval_service import (
    retrieve_support_context,
    validate_query
)


def process_support_ticket(
    text,
    include_similar_tickets=False,
    client=None
):

    text = validate_query(text)

    start = perf_counter()

    intelligence = analyze_ticket(

        text,

        classifier_backend="semantic"

    )

    retrieval = retrieve_support_context(

        text,

        include_similar_tickets=(
            include_similar_tickets
        ),

        client=client

    )

    review_reasons = list(

        intelligence.get(
            "review_reasons",
            []
        )

    )

    review_reasons.extend(
        retrieval["review_reasons"]
    )

    review_reasons = list(
        dict.fromkeys(review_reasons)
    )

    requires_human_review = bool(

        intelligence.get(
            "requires_human_review",
            True
        )

        or retrieval["requires_human_review"]

    )

    return {

        "query": text,

        "ticket_intelligence": intelligence,

        "retrieval": retrieval,

        "requires_human_review": (
            requires_human_review
        ),

        "review_reasons": review_reasons,

        "ready_for_evidence_validation": bool(

            retrieval["evidence"]

            and retrieval["knowledge_status"]
            == "retrieved"

        ),

        "automatic_response_allowed": False,

        "response_status": (
            "awaiting_rag_implementation"
        ),

        "total_latency_ms": round(

            (perf_counter() - start) * 1000,

            4

        )

    }
