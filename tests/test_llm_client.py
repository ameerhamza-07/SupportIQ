
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from google.genai import errors

from backend.services.llm_client import (
    generate_text,
    extract_token_usage,
    load_gemini_settings,
    LLMConfigurationError,
    LLMRequestError,
    LLMResponseError
)


TEST_MODEL = "test-gemini-model"


def make_response(
    text="Your refund will be processed shortly.",
    finish_reason="STOP"
):

    return SimpleNamespace(
        text=text,
        candidates=[
            SimpleNamespace(
                finish_reason=finish_reason
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=20,
            thoughts_token_count=0,
            total_token_count=120
        )
    )


def make_client(response=None):

    client = Mock()

    client.models.generate_content.return_value = (
        response if response is not None
        else make_response()
    )

    return client


def test_successful_generation():

    client = make_client()

    result = generate_text(
        prompt="Explain refund policy.",
        client=client,
        model=TEST_MODEL
    )

    assert result["status"] == "ok"

    assert result["provider"] == "gemini"

    assert result["model"] == TEST_MODEL

    assert result["finish_reason"] == "STOP"

    assert result["text"]

    assert result["usage"]["total_tokens"] == 120

    client.models.generate_content.assert_called_once()


def test_generation_configuration_forwarded():

    client = make_client()

    generate_text(
        prompt="Explain refund policy.",
        system_instruction="Be concise.",
        client=client,
        model=TEST_MODEL
    )

    kwargs = (
        client.models.generate_content.call_args.kwargs
    )

    config = kwargs["config"]

    assert config.temperature == 0.2

    assert config.max_output_tokens == 512

    assert config.system_instruction == "Be concise."

    assert config.candidate_count == 1


@pytest.mark.parametrize(
    "prompt",
    ["", "   ", None, 123]
)
def test_invalid_prompt(prompt):

    client = make_client()

    with pytest.raises(ValueError):

        generate_text(
            prompt=prompt,
            client=client,
            model=TEST_MODEL
        )

    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    ["MAX_TOKENS", "SAFETY", "UNKNOWN"]
)
def test_invalid_finish_reason(reason):

    client = make_client(
        make_response(
            finish_reason=reason
        )
    )

    with pytest.raises(LLMResponseError):

        generate_text(
            prompt="Test request",
            client=client,
            model=TEST_MODEL
        )


def test_empty_response():

    client = make_client(
        make_response(text="")
    )

    with pytest.raises(LLMResponseError):

        generate_text(
            prompt="Test request",
            client=client,
            model=TEST_MODEL
        )


def test_no_candidates():

    client = make_client(
        SimpleNamespace(
            text=None,
            candidates=[]
        )
    )

    with pytest.raises(LLMResponseError):

        generate_text(
            prompt="Test request",
            client=client,
            model=TEST_MODEL
        )


def test_missing_usage_metadata():

    usage = extract_token_usage(
        SimpleNamespace()
    )

    assert usage["input_tokens"] is None

    assert usage["output_tokens"] is None

    assert usage["total_tokens"] is None


@pytest.mark.parametrize(
    "status_code, retryable",
    [
        (400, False),
        (403, False),
        (429, True),
        (503, True)
    ]
)
def test_api_error_handling(
    status_code,
    retryable
):

    client = make_client()

    client.models.generate_content.side_effect = (
        errors.APIError(
            status_code,
            {
                "error": {
                    "code": status_code,
                    "message": "Sensitive provider details"
                }
            }
        )
    )

    with pytest.raises(LLMRequestError) as exc:

        generate_text(
            prompt="Test request",
            client=client,
            model=TEST_MODEL
        )

    assert exc.value.status_code == status_code

    assert exc.value.retryable == retryable

    assert "Sensitive provider details" not in str(
        exc.value
    )


def test_transport_error():

    client = make_client()

    client.models.generate_content.side_effect = (
        TimeoutError("Connection timed out")
    )

    with pytest.raises(LLMRequestError):

        generate_text(
            prompt="Test request",
            client=client,
            model=TEST_MODEL
        )


def test_missing_api_key(monkeypatch):

    monkeypatch.setenv(
        "GEMINI_API_KEY", ""
    )

    with pytest.raises(LLMConfigurationError):

        load_gemini_settings()


def test_missing_model(monkeypatch):

    monkeypatch.setenv(
        "GEMINI_API_KEY", "test-key"
    )

    monkeypatch.setenv(
        "GEMINI_MODEL", ""
    )

    with pytest.raises(LLMConfigurationError):

        load_gemini_settings()


def test_api_key_not_in_repr(monkeypatch):

    monkeypatch.setenv(
        "GEMINI_API_KEY", "secret-test-key"
    )

    monkeypatch.setenv(
        "GEMINI_MODEL", TEST_MODEL
    )

    settings = load_gemini_settings()

    assert "secret-test-key" not in repr(settings)
