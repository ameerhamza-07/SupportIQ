
from unittest.mock import patch

import pytest

from backend.services.rag_pipeline import (
    run_rag_pipeline,
    resolve_cited_sources,
    deduplicate_reasons,
    build_rag_fallback
)

from backend.services.response_schema import (
    SupportResponse
)


MODULE = "backend.services.rag_pipeline"


@pytest.fixture
def source():

    return {
        "citation_id": "S1",
        "document_id": "KB-REFUND-001",
        "chunk_id": "refund-001",
        "title": "Refund Policy",
        "section": "Refund Processing Time",
        "source": "refund.md",
        "document_version": "1.0.0"
    }


@pytest.fixture
def upstream_result(source):

    evidence = {
        **source,
        "text": (
            "Approved refunds are processed "
            "within 5 to 7 business days."
        ),
        "similarity": 0.75
    }

    return {
        "query": "When will I receive my refund?",
        "ticket_intelligence": {
            "intent": "track_refund",
            "category": "REFUND",
            "priority": "Medium",
            "sentiment": "Neutral",
            "confidence": 0.90
        },
        "retrieval": {
            "status": "ok",
            "knowledge_status": "retrieved",
            "document_version": "1.0.0",
            "maximum_similarity": 0.75,
            "evidence": [evidence],
            "sources": [source],
            "similar_tickets": []
        },
        "requires_human_review": False,
        "review_reasons": [],
        "total_latency_ms": 100.0
    }


@pytest.fixture
def generation_result():

    return {
        "status": "ok",
        "response": {
            "answer": (
                "Approved refunds take "
                "5 to 7 business days."
            ),
            "citations": ["S1"],
            "evidence_sufficient": True,
            "requires_human_review": False,
            "escalation_reason": None
        },
        "provider": "gemini",
        "model": "mock-model",
        "attempts": 1,
        "usage": {
            "input_tokens": 500,
            "output_tokens": 80,
            "total_tokens": 580
        },
        "requires_human_review": False,
        "review_reasons": [],
        "automatic_response_allowed": False,
        "total_latency_ms": 200.0
    }


def test_deduplicate_reasons():

    assert deduplicate_reasons(
        ["reason_a", "reason_b", "reason_a"]
    ) == [
        "reason_a",
        "reason_b"
    ]


def test_resolve_sources(source):

    result = resolve_cited_sources(
        ["S1"],
        [source]
    )

    assert result == [source]


def test_unknown_citation(source):

    with pytest.raises(ValueError):

        resolve_cited_sources(
            ["S99"],
            [source]
        )


def test_duplicate_source_ids(source):

    with pytest.raises(ValueError):

        resolve_cited_sources(
            ["S1"],
            [source, source]
        )


def test_fallback_schema():

    result = build_rag_fallback(
        "retrieval_failed"
    )

    response = SupportResponse.model_validate(
        result["response"]
    )

    assert response.requires_human_review

    assert not response.evidence_sufficient

    assert result["attempts"] == 0


def test_successful_rag(
    upstream_result,
    generation_result
):

    with patch(
        f"{MODULE}.process_support_ticket",
        return_value=upstream_result
    ), patch(
        f"{MODULE}.generate_support_draft",
        return_value=generation_result
    ) as mock_generate:

        result = run_rag_pipeline(
            "When will I receive my refund?"
        )

    assert result["status"] == "draft_generated"

    assert result["response"]["citations"] == [
        "S1"
    ]

    assert len(result["cited_sources"]) == 1

    assert not result["automatic_response_allowed"]

    assert result["validation"][
        "grounding_status"
    ] == "not_evaluated"

    mock_generate.assert_called_once()


def test_upstream_review_preserved(
    upstream_result,
    generation_result
):

    upstream_result[
        "requires_human_review"
    ] = True

    upstream_result["review_reasons"] = [
        "low_confidence"
    ]

    with patch(
        f"{MODULE}.process_support_ticket",
        return_value=upstream_result
    ), patch(
        f"{MODULE}.generate_support_draft",
        return_value=generation_result
    ) as mock_generate:

        result = run_rag_pipeline(
            "Refund policy?"
        )

    assert result["requires_human_review"]

    assert result["response"][
        "requires_human_review"
    ]

    assert "low_confidence" in (
        result["review_reasons"]
    )

    assert mock_generate.call_args.kwargs[
        "mandatory_human_review"
    ] is True


def test_missing_evidence(
    upstream_result
):

    upstream_result["retrieval"][
        "evidence"
    ] = []

    upstream_result["retrieval"][
        "sources"
    ] = []

    with patch(
        f"{MODULE}.process_support_ticket",
        return_value=upstream_result
    ), patch(
        f"{MODULE}.generate_support_draft"
    ) as mock_generate:

        result = run_rag_pipeline(
            "Refund policy?"
        )

    assert result["status"] == "fallback"

    assert result["requires_human_review"]

    assert result["generation"]["attempts"] == 0

    mock_generate.assert_not_called()


def test_retrieval_unavailable(
    upstream_result
):

    upstream_result["retrieval"][
        "knowledge_status"
    ] = "unavailable"

    with patch(
        f"{MODULE}.process_support_ticket",
        return_value=upstream_result
    ), patch(
        f"{MODULE}.generate_support_draft"
    ) as mock_generate:

        result = run_rag_pipeline(
            "Refund policy?"
        )

    assert result["status"] == "fallback"

    assert "policy_evidence_unavailable" in (
        result["review_reasons"]
    )

    mock_generate.assert_not_called()


def test_generation_failure(
    upstream_result
):

    fallback = build_rag_fallback(
        "llm_retry_exhausted"
    )

    fallback["attempts"] = 3

    with patch(
        f"{MODULE}.process_support_ticket",
        return_value=upstream_result
    ), patch(
        f"{MODULE}.generate_support_draft",
        return_value=fallback
    ):

        result = run_rag_pipeline(
            "Refund policy?"
        )

    assert result["status"] == "fallback"

    assert result["requires_human_review"]

    assert result["generation"]["attempts"] == 3

    assert "llm_retry_exhausted" in (
        result["review_reasons"]
    )


def test_citation_resolution_failure(
    upstream_result,
    generation_result
):

    generation_result["response"][
        "citations"
    ] = ["S99"]

    with patch(
        f"{MODULE}.process_support_ticket",
        return_value=upstream_result
    ), patch(
        f"{MODULE}.generate_support_draft",
        return_value=generation_result
    ):

        result = run_rag_pipeline(
            "Refund policy?"
        )

    assert result["status"] == "fallback"

    assert result["requires_human_review"]

    assert result["validation"][
        "citation_membership"
    ] == "failed"

    assert result["response"]["citations"] == []

    assert result["generation"]["attempts"] == 1


def test_invalid_query():

    with patch(
        f"{MODULE}.process_support_ticket"
    ) as mock_process:

        with pytest.raises(ValueError):

            run_rag_pipeline("")

    mock_process.assert_not_called()


def test_model_review_preserved(
    upstream_result,
    generation_result
):

    generation_result[
        "requires_human_review"
    ] = True

    generation_result["review_reasons"] = [
        "model_review_requested"
    ]

    generation_result["response"][
        "requires_human_review"
    ] = True

    generation_result["response"][
        "escalation_reason"
    ] = "Additional review required."

    with patch(
        f"{MODULE}.process_support_ticket",
        return_value=upstream_result
    ), patch(
        f"{MODULE}.generate_support_draft",
        return_value=generation_result
    ):

        result = run_rag_pipeline(
            "Refund policy?"
        )

    assert result["requires_human_review"]

    assert not result["automatic_response_allowed"]

    assert "model_review_requested" in (
        result["review_reasons"]
    )


def test_automatic_response_never_enabled(
    upstream_result,
    generation_result
):

    generation_result[
        "automatic_response_allowed"
    ] = True

    with patch(
        f"{MODULE}.process_support_ticket",
        return_value=upstream_result
    ), patch(
        f"{MODULE}.generate_support_draft",
        return_value=generation_result
    ):

        result = run_rag_pipeline(
            "Refund policy?"
        )

    assert (
        result["automatic_response_allowed"]
        is False
    )
