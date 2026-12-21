
from unittest.mock import patch

import pytest

from backend.services.llm_service import (
    generate_support_draft,
    calculate_retry_delay
)

from backend.services.llm_client import (
    LLMRequestError,
    LLMResponseError,
    LLMConfigurationError
)

from backend.services.llm_service_config import (
    LLMServiceConfig
)


@pytest.fixture
def evidence():

    return [
        {
            "citation_id": "S1",
            "title": "Refund Policy",
            "section": "Refund Processing Time",
            "text": (
                "Approved refunds are processed "
                "within 5 to 7 business days."
            )
        }
    ]


@pytest.fixture
def successful_result():

    return {
        "status": "ok",
        "provider": "gemini",
        "model": "mock-model",
        "finish_reason": "STOP",
        "usage": {
            "input_tokens": 500,
            "output_tokens": 80,
            "total_tokens": 580
        },
        "latency_ms": 100.0,
        "response": {
            "answer": (
                "Approved refunds take "
                "5 to 7 business days."
            ),
            "citations": ["S1"],
            "evidence_sufficient": True,
            "requires_human_review": False,
            "escalation_reason": None
        }
    }


@patch(
    "backend.services.llm_service.generate_structured"
)
def test_success(
    mock_generate,
    evidence,
    successful_result
):

    mock_generate.return_value = successful_result

    result = generate_support_draft(
        "When will I receive my refund?",
        evidence
    )

    assert result["status"] == "ok"

    assert result["attempts"] == 1

    assert not result["requires_human_review"]

    assert not result["automatic_response_allowed"]


@patch(
    "backend.services.llm_service.generate_structured"
)
def test_no_evidence(mock_generate):

    result = generate_support_draft(
        "Refund policy?",
        []
    )

    assert result["status"] == "fallback"

    assert result["attempts"] == 0

    assert result["requires_human_review"]

    mock_generate.assert_not_called()


@patch(
    "backend.services.llm_service.generate_structured"
)
def test_budget_exceeded(
    mock_generate,
    evidence
):

    result = generate_support_draft(
        "a" * 9000,
        evidence
    )

    # Force a smaller budget for deterministic testing.

    config = LLMServiceConfig(
        max_input_tokens=600,
        schema_token_reserve=512
    )

    mock_generate.reset_mock()

    result = generate_support_draft(
        "Refund policy?",
        evidence,
        service_config=config
    )

    assert result["status"] == "fallback"

    assert "token_budget_exceeded" in (
        result["review_reasons"]
    )

    mock_generate.assert_not_called()


@patch(
    "backend.services.llm_service.generate_structured"
)
def test_mandatory_review(
    mock_generate,
    evidence,
    successful_result
):

    mock_generate.return_value = successful_result

    result = generate_support_draft(
        "Refund policy?",
        evidence,
        mandatory_human_review=True
    )

    assert result["requires_human_review"]

    assert result["response"][
        "requires_human_review"
    ]

    assert "upstream_review_required" in (
        result["review_reasons"]
    )


@patch(
    "backend.services.llm_service.generate_structured"
)
def test_invalid_citation(
    mock_generate,
    evidence,
    successful_result
):

    successful_result["response"]["citations"] = [
        "S99"
    ]

    mock_generate.return_value = successful_result

    result = generate_support_draft(
        "Refund policy?",
        evidence
    )

    assert result["status"] == "fallback"

    assert "invalid_citation_ids" in (
        result["review_reasons"]
    )


@patch(
    "backend.services.llm_service.sleep"
)
@patch(
    "backend.services.llm_service.generate_structured"
)
def test_retry_then_success(
    mock_generate,
    mock_sleep,
    evidence,
    successful_result
):

    mock_generate.side_effect = [
        LLMRequestError(
            "Temporary failure",
            status_code=503,
            retryable=True
        ),
        successful_result
    ]

    result = generate_support_draft(
        "Refund policy?",
        evidence
    )

    assert result["status"] == "ok"

    assert result["attempts"] == 2

    assert mock_generate.call_count == 2

    mock_sleep.assert_called_once()


@patch(
    "backend.services.llm_service.sleep"
)
@patch(
    "backend.services.llm_service.generate_structured"
)
def test_retry_exhausted(
    mock_generate,
    mock_sleep,
    evidence
):

    mock_generate.side_effect = LLMRequestError(
        "Rate limit",
        status_code=429,
        retryable=True
    )

    result = generate_support_draft(
        "Refund policy?",
        evidence
    )

    assert result["status"] == "fallback"

    assert result["attempts"] == 3

    assert mock_generate.call_count == 3

    assert mock_sleep.call_count == 2

    assert "llm_retry_exhausted" in (
        result["review_reasons"]
    )


@patch(
    "backend.services.llm_service.sleep"
)
@patch(
    "backend.services.llm_service.generate_structured"
)
def test_non_retryable_error(
    mock_generate,
    mock_sleep,
    evidence
):

    mock_generate.side_effect = LLMRequestError(
        "Bad request",
        status_code=400,
        retryable=False
    )

    result = generate_support_draft(
        "Refund policy?",
        evidence
    )

    assert result["status"] == "fallback"

    assert result["attempts"] == 1

    mock_sleep.assert_not_called()


@patch(
    "backend.services.llm_service.generate_structured"
)
def test_invalid_response(
    mock_generate,
    evidence
):

    mock_generate.side_effect = LLMResponseError(
        "Invalid structured response"
    )

    result = generate_support_draft(
        "Refund policy?",
        evidence
    )

    assert result["status"] == "fallback"

    assert "invalid_llm_response" in (
        result["review_reasons"]
    )


@patch(
    "backend.services.llm_service.generate_structured"
)
def test_configuration_error(
    mock_generate,
    evidence
):

    mock_generate.side_effect = (
        LLMConfigurationError(
            "Configuration unavailable"
        )
    )

    result = generate_support_draft(
        "Refund policy?",
        evidence
    )

    assert result["status"] == "fallback"

    assert "llm_configuration_error" in (
        result["review_reasons"]
    )


def test_exponential_backoff():

    config = LLMServiceConfig(
        jitter_seconds=0
    )

    assert calculate_retry_delay(
        1, config
    ) == 1.0

    assert calculate_retry_delay(
        2, config
    ) == 2.0

    assert calculate_retry_delay(
        3, config
    ) == 4.0

    assert calculate_retry_delay(
        10, config
    ) == 4.0


@patch(
    "backend.services.llm_service.generate_structured"
)
def test_insufficient_evidence(
    mock_generate,
    evidence,
    successful_result
):

    successful_result["response"] = {
        "answer": "I need additional information.",
        "citations": [],
        "evidence_sufficient": False,
        "requires_human_review": True,
        "escalation_reason": (
            "Insufficient policy evidence."
        )
    }

    mock_generate.return_value = successful_result

    result = generate_support_draft(
        "Refund policy?",
        evidence
    )

    assert result["requires_human_review"]

    assert not result["automatic_response_allowed"]
