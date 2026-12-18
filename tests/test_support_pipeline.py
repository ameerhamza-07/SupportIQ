
import pytest

import backend.services.support_pipeline as pipeline


@pytest.fixture
def mocked_pipeline(monkeypatch):

    intelligence = {

        "intent": "track_refund",

        "trusted_intent": "track_refund",

        "category": "REFUND",

        "requires_human_review": False,

        "review_reasons": []

    }

    retrieval = {

        "status": "ok",

        "knowledge_status": "retrieved",

        "evidence": [
            {"citation_id": "S1"}
        ],

        "requires_human_review": False,

        "review_reasons": []

    }

    monkeypatch.setattr(

        pipeline,

        "analyze_ticket",

        lambda *args, **kwargs: intelligence

    )

    monkeypatch.setattr(

        pipeline,

        "retrieve_support_context",

        lambda *args, **kwargs: retrieval

    )

    return intelligence, retrieval


def test_successful_pipeline(
    mocked_pipeline
):

    result = pipeline.process_support_ticket(
        "Refund status"
    )

    assert result[
        "ready_for_evidence_validation"
    ]

    assert not result[
        "automatic_response_allowed"
    ]

    assert not result[
        "requires_human_review"
    ]


def test_classifier_escalation_preserved(
    mocked_pipeline
):

    intelligence, retrieval = mocked_pipeline

    intelligence[
        "requires_human_review"
    ] = True

    intelligence["review_reasons"] = [
        "low_confidence"
    ]

    result = pipeline.process_support_ticket(
        "Refund status"
    )

    assert result[
        "requires_human_review"
    ]

    assert "low_confidence" in (
        result["review_reasons"]
    )


def test_retrieval_escalation_preserved(
    mocked_pipeline
):

    intelligence, retrieval = mocked_pipeline

    retrieval["requires_human_review"] = True

    retrieval["review_reasons"] = [
        "knowledge_retrieval_error"
    ]

    retrieval["knowledge_status"] = (
        "unavailable"
    )

    retrieval["evidence"] = []

    result = pipeline.process_support_ticket(
        "Refund status"
    )

    assert result[
        "requires_human_review"
    ]

    assert not result[
        "ready_for_evidence_validation"
    ]


def test_review_reason_deduplication(
    mocked_pipeline
):

    intelligence, retrieval = mocked_pipeline

    intelligence["review_reasons"] = [
        "shared_reason"
    ]

    retrieval["review_reasons"] = [
        "shared_reason"
    ]

    result = pipeline.process_support_ticket(
        "Refund status"
    )

    assert result["review_reasons"] == [
        "shared_reason"
    ]


def test_invalid_input():

    with pytest.raises(ValueError):

        pipeline.process_support_ticket(
            " "
        )


def test_automatic_response_disabled(
    mocked_pipeline
):

    result = pipeline.process_support_ticket(
        "Refund status"
    )

    assert result[
        "automatic_response_allowed"
    ] is False

    assert result["response_status"] == (
        "awaiting_rag_implementation"
    )
