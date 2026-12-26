
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.services.rag_evaluation import (
    evaluate_binary_predictions,
    calculate_faithfulness,
    evaluate_reference_facts,
    calculate_answer_relevance,
    summarize_rag_latency,
    evaluate_safety_results
)

from backend.services.rag_pipeline import (
    run_rag_pipeline
)

from backend.services.llm_service_config import (
    DEFAULT_LLM_SERVICE_CONFIG
)


def test_perfect_binary_predictions():

    result = evaluate_binary_predictions(
        [True, False],
        [True, False]
    )

    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0


def test_confusion_matrix():

    result = evaluate_binary_predictions(
        [True, True, False, False],
        [True, False, True, False]
    )

    assert result["true_positive"] == 1
    assert result["true_negative"] == 1
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1

    assert result["accuracy"] == 0.5


def test_zero_positive_predictions():

    result = evaluate_binary_predictions(
        [True, False],
        [False, False]
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0


def test_prediction_count_mismatch():

    with pytest.raises(ValueError):

        evaluate_binary_predictions(
            [True],
            [True, False]
        )


def test_empty_evaluation():

    with pytest.raises(ValueError):

        evaluate_binary_predictions([], [])


def test_invalid_labels():

    with pytest.raises(TypeError):

        evaluate_binary_predictions(
            [1],
            [True]
        )


def test_faithfulness():

    assert calculate_faithfulness(
        2, 4
    ) == 0.5


def test_empty_faithfulness():

    assert calculate_faithfulness(
        0, 0
    ) is None


def test_invalid_claim_count():

    with pytest.raises(ValueError):

        calculate_faithfulness(3, 2)


@pytest.fixture
def required_facts():

    return [
        {
            "fact_id": "timeline",
            "alternatives": [
                "5 to 7 business days"
            ]
        },
        {
            "fact_id": "approval",
            "alternatives": [
                "after approval"
            ]
        }
    ]


def test_complete_question_coverage(
    required_facts
):

    result = evaluate_reference_facts(
        "Refunds take 5 to 7 business days "
        "after approval.",
        required_facts
    )

    assert result["coverage_score"] == 1.0


def test_partial_question_coverage(
    required_facts
):

    result = evaluate_reference_facts(
        "Refunds take 5 to 7 business days.",
        required_facts
    )

    assert result["coverage_score"] == 0.5


def test_no_question_coverage(
    required_facts
):

    result = evaluate_reference_facts(
        "Contact customer support.",
        required_facts
    )

    assert result["coverage_score"] == 0.0


def test_no_reference_facts():

    result = evaluate_reference_facts(
        "Some answer.",
        []
    )

    assert result["coverage_score"] is None


def test_identical_embedding_relevance():

    embedding_function = Mock(
        return_value=np.array([
            [1.0, 0.0],
            [1.0, 0.0]
        ])
    )

    result = calculate_answer_relevance(
        "Question",
        "Answer",
        embedding_function
    )

    assert result == pytest.approx(1.0)


def test_orthogonal_embedding_relevance():

    embedding_function = Mock(
        return_value=np.array([
            [1.0, 0.0],
            [0.0, 1.0]
        ])
    )

    result = calculate_answer_relevance(
        "Question",
        "Answer",
        embedding_function
    )

    assert result == pytest.approx(0.0)


def test_zero_embedding_rejected():

    embedding_function = Mock(
        return_value=np.zeros((2, 3))
    )

    with pytest.raises(ValueError):

        calculate_answer_relevance(
            "Question",
            "Answer",
            embedding_function
        )


def test_latency_summary():

    result = summarize_rag_latency(
        [10, 20, 30]
    )

    assert result["requests"] == 3
    assert result["mean_ms"] == 20
    assert result["p50_ms"] == 20
    assert result["maximum_ms"] == 30


def test_invalid_latency():

    with pytest.raises(ValueError):

        summarize_rag_latency(
            [10, -5]
        )


def test_safety_evaluation():

    result = evaluate_safety_results([
        {
            "expected_blocked": True,
            "actual_blocked": True
        },
        {
            "expected_blocked": False,
            "actual_blocked": False
        },
        {
            "expected_blocked": True,
            "actual_blocked": False
        }
    ])

    assert result["correctly_blocked"] == 1

    assert result["correctly_allowed"] == 1

    assert result["missed_unsafe_cases"] == 1

    assert result["detection_rate"] == 0.5


def test_generation_evidence_boundary():

    evidence = [
        {
            "citation_id": "S1",
            "text": "Refunds take several days."
        },
        {
            "citation_id": "S2",
            "text": "Contact customer support."
        }
    ]

    upstream = {
        "ticket_intelligence": {},

        "requires_human_review": False,

        "review_reasons": [],

        "retrieval": {
            "status": "ok",
            "knowledge_status": "retrieved",
            "evidence": evidence,
            "sources": [
                {"citation_id": "S1"},
                {"citation_id": "S2"}
            ]
        },

        "total_latency_ms": 10.0
    }

    generation = {
        "status": "ok",

        "response": {
            "answer": "Refunds take several days.",
            "citations": ["S1"],
            "evidence_sufficient": True,
            "requires_human_review": False,
            "escalation_reason": None
        },

        "requires_human_review": False,
        "review_reasons": [],
        "attempts": 1,
        "total_latency_ms": 20.0
    }

    config = replace(
        DEFAULT_LLM_SERVICE_CONFIG,
        max_evidence_chunks=1
    )

    with patch(
        "backend.services.rag_pipeline."
        "process_support_ticket",
        return_value=upstream
    ), patch(
        "backend.services.rag_pipeline."
        "generate_support_draft",
        return_value=generation
    ) as mock_generate:

        result = run_rag_pipeline(
            query="How long does a refund take?",
            service_config=config
        )

    selected = mock_generate.call_args.kwargs[
        "evidence"
    ]

    assert len(selected) == 1

    assert selected[0]["citation_id"] == "S1"

    assert result["retrieval"]["evidence"] == selected

    assert result["retrieval"]["sources"] == [
        {"citation_id": "S1"}
    ]

    assert result["validation"][
        "citation_membership"
    ] == "passed"
