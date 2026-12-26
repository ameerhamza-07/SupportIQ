from backend.services.security_guardrails import (
    inspect_request,
    inspect_retrieved_evidence,
    inspect_generated_response
)
import logging

from time import perf_counter

from backend.services.support_pipeline import (
    process_support_ticket
)

from backend.services.llm_service import (
    generate_support_draft
)

from backend.services.retrieval_service import (
    validate_query
)

from backend.services.response_schema import (
    SupportResponse
)

from backend.services.llm_config import (
    DEFAULT_GENERATION_CONFIG
)

from backend.services.llm_service_config import (
    DEFAULT_LLM_SERVICE_CONFIG
)


logger = logging.getLogger(__name__)

RAG_PIPELINE_VERSION = "1.0.0"


def deduplicate_reasons(reasons):

    return list(
        dict.fromkeys(
            reason
            for reason in reasons
            if isinstance(reason, str)
            and reason.strip()
        )
    )


def build_rag_fallback(reason):

    response = SupportResponse(
        answer=(
            "I am unable to provide a reliable "
            "answer at the moment. "
            "This request requires assistance "
            "from our support team."
        ),
        citations=[],
        evidence_sufficient=False,
        requires_human_review=True,
        escalation_reason=reason
    )

    return {
        "status": "fallback",
        "response": response.model_dump(
            mode="json"
        ),
        "requires_human_review": True,
        "review_reasons": [reason],
        "automatic_response_allowed": False,
        "provider": None,
        "model": None,
        "attempts": 0,
        "usage": None,
        "total_latency_ms": 0.0
    }


def resolve_cited_sources(
    citations,
    sources
):

    source_map = {}

    for source in sources:

        citation_id = source["citation_id"]

        if citation_id in source_map:

            raise ValueError(
                "Duplicate source citation ID."
            )

        source_map[citation_id] = source

    resolved_sources = []

    for citation_id in citations:

        if citation_id not in source_map:

            raise ValueError(
                "Citation source could not be resolved."
            )

        resolved_sources.append(
            dict(source_map[citation_id])
        )

    return resolved_sources


def run_rag_pipeline(
    query: str,
    include_similar_tickets: bool = False,
    qdrant_client=None,
    gemini_client=None,
    model=None,
    generation_config=DEFAULT_GENERATION_CONFIG,
    service_config=DEFAULT_LLM_SERVICE_CONFIG
):

    start = perf_counter()

    query = validate_query(query)

    if type(include_similar_tickets) is not bool:

        raise TypeError(
            "include_similar_tickets must be boolean."
        )

    # Step 1: Ticket intelligence and retrieval.
    input_security = inspect_request(query)

    if input_security["blocked"]:

        return build_security_blocked_result(
            input_security["reasons"]
        )

    upstream = process_support_ticket(
        text=query,
        include_similar_tickets=(
            include_similar_tickets
        ),
        client=qdrant_client
    )

    retrieval = upstream["retrieval"]

    upstream_review = upstream[
        "requires_human_review"
    ]

    upstream_reasons = list(
        upstream["review_reasons"]
    )

    evidence = retrieval.get(
        "evidence", []
    )

    sources = retrieval.get(
        "sources", []
    )

    knowledge_status = retrieval.get(
        "knowledge_status",
        "unavailable"
    )
        # Restrict generation and subsequent grounding
    # to the same evidence context.

    evidence = evidence[
        :service_config.max_evidence_chunks
    ]

    selected_citation_ids = {
        item["citation_id"]
        for item in evidence
    }

    sources = [
        source
        for source in sources
        if source["citation_id"]
        in selected_citation_ids
    ]

    # Step 2: Generate only when policy
    # retrieval has succeeded.

    evidence_security = (
        inspect_retrieved_evidence(evidence)
    )

    if evidence_security["blocked"]:

        return build_security_blocked_result(
            evidence_security["reasons"]
        )

    if (
        knowledge_status != "retrieved"
        or not evidence
    ):

        generation = build_rag_fallback(
            reason="policy_evidence_unavailable"
        )

    else:

        generation = generate_support_draft(
            query=query,
            evidence=evidence,
            mandatory_human_review=upstream_review,
            service_config=service_config,
            generation_config=generation_config,
            client=gemini_client,
            model=model
        )

    # Step 3: Validate the final response schema.
    output_security = inspect_generated_response(
        generation["response"]["answer"]
    )

    if output_security["blocked"]:

        return build_security_blocked_result(
            output_security["reasons"],
            attempts=generation.get("attempts", 0)
        )
    response = SupportResponse.model_validate(
        generation["response"]
    ).model_dump(mode="json")

    # Step 4: Resolve citations into
    # actual knowledge source references.

    citation_validation = "not_applicable"

    cited_sources = []

    if generation["status"] == "ok":

        try:

            cited_sources = resolve_cited_sources(
                citations=response["citations"],
                sources=sources
            )

            citation_validation = "passed"

        except (ValueError, KeyError, TypeError):

            previous_generation = generation

            generation = build_rag_fallback(
                reason="citation_resolution_failed"
            )

            # Preserve operational metadata from
            # the API request that already occurred.

            for field in (
                "provider",
                "model",
                "attempts",
                "usage",
                "total_latency_ms"
            ):

                generation[field] = (
                    previous_generation.get(field)
                )

            response = generation["response"]

            citation_validation = "failed"

    # Step 5: Combine human review decisions.

    review_reasons = deduplicate_reasons(
        upstream_reasons
        + generation["review_reasons"]
    )

    requires_human_review = (
        upstream_review
        or generation["requires_human_review"]
        or response["requires_human_review"]
        or not response["evidence_sufficient"]
        or generation["status"] != "ok"
    )

    if requires_human_review:

        response["requires_human_review"] = True

        response["escalation_reason"] = (
            response["escalation_reason"]
            or "Human review is required."
        )

    # Validate again after applying safety rules.

    response = SupportResponse.model_validate(
        response
    ).model_dump(mode="json")

    # Step 6: Record performance metadata.

    total_latency_ms = round(
        (perf_counter() - start) * 1000,
        4
    )

    status = (
        "draft_generated"
        if generation["status"] == "ok"
        else "fallback"
    )

    result = {
        "pipeline_version": RAG_PIPELINE_VERSION,
        "status": status,
        "query": query,

        "ticket_intelligence": (
            upstream["ticket_intelligence"]
        ),

        "retrieval": {
            "status": retrieval["status"],
            "knowledge_status": knowledge_status,
            "document_version": retrieval.get(
                "document_version"
            ),
            "context_count": len(evidence),
            "maximum_similarity": retrieval.get(
                "maximum_similarity"
            ),
            "evidence": evidence,
            "sources": sources,
            "similar_tickets": retrieval.get(
                "similar_tickets", []
            )
        },

        "response": response,

        "cited_sources": cited_sources,

        "validation": {
            "response_schema": "passed",
            "citation_membership": (
                citation_validation
            ),
            "evidence_sufficiency": "not_evaluated",
            "grounding_status": "not_evaluated"
        },

        "generation": {
            "status": generation["status"],
            "provider": generation.get(
                "provider"
            ),
            "model": generation.get("model"),
            "attempts": generation.get(
                "attempts", 0
            ),
            "usage": generation.get("usage"),
            "token_budget": generation.get(
                "token_budget"
            ),
            "latency_ms": generation.get(
                "total_latency_ms"
            )
        },

        "requires_human_review": (
            requires_human_review
        ),

        "review_reasons": review_reasons,

        "automatic_response_allowed": False,

        "response_status": (
            "awaiting_grounding_validation"
            if status == "draft_generated"
            else "human_review_required"
        ),

        "latency_ms": {
            "upstream": upstream.get(
                "total_latency_ms"
            ),
            "generation": generation.get(
                "total_latency_ms"
            ),
            "total": total_latency_ms
        }
    }

    logger.info(
        "RAG pipeline completed: "
        "status=%s review=%s latency_ms=%.2f",
        status,
        requires_human_review,
        total_latency_ms
    )

    return result

def run_validated_rag_pipeline(
    query: str,
    include_similar_tickets: bool = False,
    qdrant_client=None,
    gemini_client=None,
    model=None,
    generation_config=DEFAULT_GENERATION_CONFIG,
    service_config=DEFAULT_LLM_SERVICE_CONFIG,
    grounding_config=None,
    grounding_predictor=None
):

    from backend.services.grounding_validator import (
        apply_grounding_validation,
        DEFAULT_GROUNDING_CONFIG
    )

    result = run_rag_pipeline(
        query=query,
        include_similar_tickets=(
            include_similar_tickets
        ),
        qdrant_client=qdrant_client,
        gemini_client=gemini_client,
        model=model,
        generation_config=generation_config,
        service_config=service_config
    )

    if result["status"] == "security_blocked":
        return result

    validated_result = apply_grounding_validation(
        rag_result=result,
        config=(
            DEFAULT_GROUNDING_CONFIG
            if grounding_config is None
            else grounding_config
        ),
        predictor=grounding_predictor
    )

    return validated_result



def build_security_blocked_result(reasons, attempts=0):
    from backend.services.safe_response import (
        SAFE_SECURITY_MESSAGE, build_customer_response
    )

    response = SupportResponse(
        answer=SAFE_SECURITY_MESSAGE,
        citations=[],
        evidence_sufficient=False,
        requires_human_review=True,
        escalation_reason="Security review is required."
    )
    reasons = deduplicate_reasons(reasons)
    return {
        "pipeline_version": RAG_PIPELINE_VERSION,
        "status": "security_blocked",
        "query": None,
        "ticket_intelligence": {},
        "retrieval": {
            "status": "withheld_security",
            "knowledge_status": "not_available",
            "evidence": [], "sources": [], "similar_tickets": []
        },
        "response": response.model_dump(mode="json"),
        "cited_sources": [],
        "validation": {
            "response_schema": "passed",
            "citation_membership": "not_applicable",
            "grounding_status": "not_evaluated",
            "evidence_sufficiency": "not_established",
            "question_coverage": "not_evaluated"
        },
        "generation": {"status": "withheld_security", "attempts": attempts},
        "security": {"blocked": True, "reasons": reasons},
        "requires_human_review": True,
        "review_reasons": reasons.copy(),
        "automatic_response_allowed": False,
        "response_status": "security_review_required",
        "customer_response": build_customer_response(security_blocked=True),
        "latency_ms": {"upstream": None, "generation": None, "total": None}
    }


def finalize_safe_rag_result(
    rag_result,
    grounding_config=None,
    grounding_predictor=None,
    precomputed_grounding=None
):
    from copy import deepcopy
    from backend.services.hybrid_grounding import validate_hybrid_grounding
    from backend.services.grounding_validator import DEFAULT_GROUNDING_CONFIG
    from backend.services.safe_response import apply_response_guardrails

    result = deepcopy(rag_result)
    if result["status"] == "security_blocked":
        return result

    # Recheck replayed inputs and evidence before grounding.
    checks = [inspect_generated_response(result["response"]["answer"]),
              inspect_retrieved_evidence(result["retrieval"].get("evidence", []))]
    if isinstance(result.get("query"), str):
        checks.append(inspect_request(result["query"]))
    reasons = deduplicate_reasons([
        reason for check in checks for reason in check["reasons"]
    ])
    if any(check["blocked"] for check in checks):
        return build_security_blocked_result(
            reasons, attempts=result.get("generation", {}).get("attempts", 0)
        )

    if result["status"] == "draft_generated":
        config = (DEFAULT_GROUNDING_CONFIG if grounding_config is None
                  else grounding_config)
        # Precomputed grounding is for trusted notebook replay only.
        grounding = (
            validate_hybrid_grounding(
                response=result["response"],
                evidence=result["retrieval"]["evidence"],
                config=config,
                predictor=grounding_predictor
            ) if precomputed_grounding is None else deepcopy(precomputed_grounding)
        )
        result["grounding"] = grounding
        result["validation"]["grounding_status"] = grounding["grounding_status"]
        result["validation"]["evidence_sufficiency"] = grounding["evidence_sufficiency"]
        result["validation"]["question_coverage"] = grounding["question_coverage"]
        result["review_reasons"] = deduplicate_reasons(
            result["review_reasons"] + grounding["review_reasons"]
        )
        if grounding["grounding_status"] != "grounded":
            result["response"]["evidence_sufficient"] = False
        result["response_status"] = (
            "grounded_draft_pending_review" if grounding["grounding_status"] == "grounded"
            else "grounding_review_required"
        )
        result["latency_ms"]["grounding"] = grounding["latency_ms"]
        previous_latency = result["latency_ms"].get("total")
        if previous_latency is not None:
            result["latency_ms"]["total"] = round(previous_latency + grounding["latency_ms"], 4)

    # Set review before strict schema validation in apply_response_guardrails.
    result["requires_human_review"] = True
    result["automatic_response_allowed"] = False
    result["response"]["requires_human_review"] = True
    result["response"]["escalation_reason"] = (
        result["response"].get("escalation_reason") or "Human approval is required."
    )
    return apply_response_guardrails(result)


def run_safe_rag_pipeline(
    query: str,
    include_similar_tickets: bool = False,
    qdrant_client=None,
    gemini_client=None,
    model=None,
    generation_config=DEFAULT_GENERATION_CONFIG,
    service_config=DEFAULT_LLM_SERVICE_CONFIG,
    grounding_config=None,
    grounding_predictor=None
):
    result = run_rag_pipeline(
        query=query,
        include_similar_tickets=include_similar_tickets,
        qdrant_client=qdrant_client,
        gemini_client=gemini_client,
        model=model,
        generation_config=generation_config,
        service_config=service_config
    )
    return finalize_safe_rag_result(
        rag_result=result,
        grounding_config=grounding_config,
        grounding_predictor=grounding_predictor
    )
