
from unittest.mock import Mock, patch

import pytest

from backend.services.claim_extraction import (
    extract_claims
)

from backend.services.grounding_validator import (
    GroundingConfig,
    classify_claim,
    select_cited_evidence,
    validate_grounding,
    apply_grounding_validation
)

from backend.services.rag_pipeline import (
    run_validated_rag_pipeline
)


ENTAILMENT = {
    "entailment": 0.95,
    "neutral": 0.04,
    "contradiction": 0.01
}

NEUTRAL = {
    "entailment": 0.05,
    "neutral": 0.90,
    "contradiction": 0.05
}

CONTRADICTION = {
    "entailment": 0.01,
    "neutral": 0.04,
    "contradiction": 0.95
}


@pytest.fixture
def evidence():

    return [
        {
            "citation_id": "S1",
            "text": (
                "Approved refunds are processed "
                "within 5 to 7 business days "
                "after approval."
            )
        }
    ]


@pytest.fixture
def response():

    return {
        "answer": (
            "Approved refunds are processed "
            "within 5 to 7 business days "
            "after approval."
        ),
        "citations": ["S1"],
        "evidence_sufficient": True,
        "requires_human_review": False,
        "escalation_reason": None
    }


@pytest.fixture
def rag_result(response, evidence):

    return {
        "status": "draft_generated",
        "response": response,
        "retrieval": {
            "evidence": evidence
        },
        "validation": {
            "grounding_status": "not_evaluated"
        },
        "requires_human_review": False,
        "review_reasons": [],
        "automatic_response_allowed": False,
        "latency_ms": {
            "total": 100.0
        }
    }


def test_sentence_extraction():

    result = extract_claims(
        "Refunds take five days. "
        "Contact customer support."
    )

    assert len(result) == 2


def test_contrastive_clause_extraction():

    result = extract_claims(
        "Refunds take five days, "
        "though providers may introduce delays."
    )

    assert len(result) == 2


def test_claim_limit():

    with pytest.raises(ValueError):

        extract_claims(
            "Claim one. Claim two.",
            max_claims=1
        )


def test_invalid_grounding_config():

    with pytest.raises(ValueError):

        GroundingConfig(
            min_entailment=1.5
        )


def test_entailment():

    assert classify_claim(
        [ENTAILMENT]
    ) == "supported"


def test_neutral():

    assert classify_claim(
        [NEUTRAL]
    ) == "unsupported"


def test_contradiction():

    assert classify_claim(
        [CONTRADICTION]
    ) == "contradicted"


def test_conflicting_evidence():

    assert classify_claim(
        [ENTAILMENT, CONTRADICTION]
    ) == "conflicting_evidence"


def test_cited_evidence_selection(evidence):

    result = select_cited_evidence(
        ["S1"],
        evidence
    )

    assert result == evidence


def test_unknown_citation(evidence):

    with pytest.raises(ValueError):

        select_cited_evidence(
            ["S99"],
            evidence
        )


def test_duplicate_citation(evidence):

    with pytest.raises(ValueError):

        select_cited_evidence(
            ["S1"],
            evidence + evidence
        )


def test_grounded_response(
    response,
    evidence
):

    predictor = Mock(
        return_value=[ENTAILMENT]
    )

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["grounding_status"] == "grounded"

    assert result["grounding_score"] == 1.0

    assert result["supported_claims"] == 1

    assert result["question_coverage"] == "not_evaluated"

    assert result["requires_human_review"]

    assert not result["automatic_response_allowed"]


def test_unsupported_response(
    response,
    evidence
):

    predictor = Mock(
        return_value=[NEUTRAL]
    )

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["grounding_status"] == "not_grounded"

    assert result["unsupported_claims"] == 1

    assert result["grounding_score"] == 0.0

    assert result["requires_human_review"]


def test_contradicted_response(
    response,
    evidence
):

    predictor = Mock(
        return_value=[CONTRADICTION]
    )

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["contradicted_claims"] == 1

    assert "contradicted_claim_detected" in (
        result["review_reasons"]
    )


def test_partial_grounding(
    response,
    evidence
):

    response["answer"] = (
        "Approved refunds take five to seven days. "
        "All customers receive cashback."
    )

    predictor = Mock(
        return_value=[
            ENTAILMENT,
            NEUTRAL
        ]
    )

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["grounding_score"] == 0.5

    assert result["grounding_status"] == "not_grounded"


def test_invalid_citation_skips_nli(
    response,
    evidence
):

    response["citations"] = ["S99"]

    predictor = Mock()

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["citation_integrity"] == "failed"

    assert result["requires_human_review"]

    predictor.assert_not_called()


def test_nli_failure(
    response,
    evidence
):

    predictor = Mock(
        side_effect=RuntimeError(
            "Model unavailable"
        )
    )

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["grounding_status"] == "unavailable"

    assert result["requires_human_review"]

    assert not result["automatic_response_allowed"]


def test_insufficient_evidence_skips_nli(
    response,
    evidence
):

    response.update({
        "citations": [],
        "evidence_sufficient": False,
        "requires_human_review": True,
        "escalation_reason": "Insufficient evidence."
    })

    predictor = Mock()

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["grounding_status"] == "not_evaluated"

    predictor.assert_not_called()


def test_only_cited_sources_used(
    response,
    evidence
):

    evidence.append({
        "citation_id": "S2",
        "text": "Uncited policy information."
    })

    predictor = Mock(
        return_value=[ENTAILMENT]
    )

    validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    premises, hypotheses = (
        predictor.call_args.args
    )

    assert premises == [
        evidence[0]["text"]
    ]

    assert len(hypotheses) == 1


def test_invalid_probability(
    response,
    evidence
):

    predictor = Mock(
        return_value=[{
            "entailment": 2.0,
            "neutral": 0.0,
            "contradiction": 0.0
        }]
    )

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["grounding_status"] == "unavailable"


def test_grounding_integration(rag_result):

    predictor = Mock(
        return_value=[ENTAILMENT]
    )

    result = apply_grounding_validation(
        rag_result,
        predictor=predictor
    )

    assert result["validation"][
        "grounding_status"
    ] == "grounded"

    assert result["response_status"] == (
        "grounded_draft_pending_review"
    )

    assert result["requires_human_review"]

    assert not result["automatic_response_allowed"]

    assert rag_result["validation"][
        "grounding_status"
    ] == "not_evaluated"


def test_integration_downgrades_sufficiency(
    rag_result
):

    predictor = Mock(
        return_value=[NEUTRAL]
    )

    result = apply_grounding_validation(
        rag_result,
        predictor=predictor
    )

    assert not result["response"][
        "evidence_sufficient"
    ]

    assert result["response_status"] == (
        "grounding_review_required"
    )

    assert result["requires_human_review"]


def test_upstream_review_preserved(rag_result):

    rag_result["requires_human_review"] = True

    rag_result["review_reasons"] = [
        "low_confidence"
    ]

    predictor = Mock(
        return_value=[ENTAILMENT]
    )

    result = apply_grounding_validation(
        rag_result,
        predictor=predictor
    )

    assert "low_confidence" in (
        result["review_reasons"]
    )

    assert result["requires_human_review"]


def test_validated_pipeline_wrapper(rag_result):

    predictor = Mock(
        return_value=[ENTAILMENT]
    )

    with patch(
        "backend.services.rag_pipeline.run_rag_pipeline",
        return_value=rag_result
    ) as mock_rag:

        result = run_validated_rag_pipeline(
            query="What is the refund timeline?",
            grounding_predictor=predictor
        )

    mock_rag.assert_called_once()

    assert result["grounding"][
        "grounding_status"
    ] == "grounded"

    assert not result["automatic_response_allowed"]


def test_prediction_count_mismatch(
    response,
    evidence
):

    predictor = Mock(
        return_value=[]
    )

    result = validate_grounding(
        response,
        evidence,
        predictor=predictor
    )

    assert result["grounding_status"] == "unavailable"

    assert result["requires_human_review"]
