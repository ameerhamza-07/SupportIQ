
import pytest

from backend.services.token_budget import (
    estimate_tokens,
    evaluate_token_budget
)

from backend.services.llm_service_config import (
    LLMServiceConfig
)


def test_empty_text():

    assert estimate_tokens("") == 0


def test_token_estimation():

    assert estimate_tokens("abcdef") == 2


def test_invalid_text():

    with pytest.raises(TypeError):

        estimate_tokens(None)


def test_unicode_estimation():

    assert estimate_tokens("नमस्ते") > 0


def test_valid_budget():

    result = evaluate_token_budget(
        prompt="Refund policy",
        system_instruction="Use policy evidence.",
        max_output_tokens=512
    )

    assert result["within_budget"]


def test_input_budget_exceeded():

    result = evaluate_token_budget(
        prompt="a" * 20000,
        system_instruction="Support assistant",
        max_output_tokens=512
    )

    assert not result["within_budget"]


def test_output_budget_exceeded():

    result = evaluate_token_budget(
        prompt="Refund policy",
        system_instruction="Support assistant",
        max_output_tokens=1024
    )

    assert not result["within_budget"]


def test_invalid_output_limit():

    with pytest.raises(ValueError):

        evaluate_token_budget(
            prompt="Refund policy",
            system_instruction="Support assistant",
            max_output_tokens=0
        )


def test_invalid_attempts():

    with pytest.raises(ValueError):

        LLMServiceConfig(max_attempts=0)


def test_invalid_retry_delay():

    with pytest.raises(ValueError):

        LLMServiceConfig(
            base_retry_delay=5,
            max_retry_delay=2
        )


def test_invalid_schema_reserve():

    with pytest.raises(ValueError):

        LLMServiceConfig(
            max_input_tokens=100,
            schema_token_reserve=512
        )
