
import json

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.services.llm_client import (
    generate_structured,
    LLMResponseError
)

from backend.services.response_schema import (
    SupportResponse
)


def make_payload():

    return {
        "answer": (
            "Approved refunds are processed "
            "within 5–7 business days."
        ),
        "citations": ["S1"],
        "evidence_sufficient": True,
        "requires_human_review": False,
        "escalation_reason": None
    }


def make_client(text):

    client = Mock()

    client.models.generate_content.return_value = (
        SimpleNamespace(
            text=text,
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP"
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=200,
                candidates_token_count=50,
                total_token_count=250
            )
        )
    )

    return client


def test_successful_structured_generation():

    client = make_client(
        json.dumps(make_payload())
    )

    result = generate_structured(
        prompt="Explain the refund policy.",
        response_schema=SupportResponse,
        client=client,
        model="test-model"
    )

    assert result["status"] == "ok"

    assert result["response"]["citations"] == ["S1"]

    assert result["usage"]["total_tokens"] == 250

    assert "text" not in result

    client.models.generate_content.assert_called_once()


def test_structured_configuration_forwarded():

    client = make_client(
        json.dumps(make_payload())
    )

    generate_structured(
        prompt="Explain refund policy.",
        response_schema=SupportResponse,
        client=client,
        model="test-model"
    )

    config = (
        client.models.generate_content
        .call_args.kwargs["config"]
    )

    assert config.response_mime_type == (
        "application/json"
    )

    assert config.response_schema is not None

    assert config.temperature == 0.2


def test_invalid_json():

    client = make_client(
        "This is not JSON."
    )

    with pytest.raises(LLMResponseError):

        generate_structured(
            prompt="Test request",
            response_schema=SupportResponse,
            client=client,
            model="test-model"
        )


def test_invalid_response_consistency():

    payload = make_payload()

    payload["citations"] = []

    client = make_client(
        json.dumps(payload)
    )

    with pytest.raises(LLMResponseError):

        generate_structured(
            prompt="Test request",
            response_schema=SupportResponse,
            client=client,
            model="test-model"
        )


def test_invalid_response_schema():

    client = Mock()

    with pytest.raises(TypeError):

        generate_structured(
            prompt="Test request",
            response_schema=dict,
            client=client,
            model="test-model"
        )

    client.models.generate_content.assert_not_called()
def test_gemini_schema_compatibility():

    import json

    from backend.services.llm_client import (
        build_gemini_schema
    )

    from backend.services.response_schema import (
        SupportResponse
    )

    schema = build_gemini_schema(
        SupportResponse
    )

    assert "additionalProperties" not in json.dumps(
        schema
    )

    original_schema = (
        SupportResponse.model_json_schema()
    )

    assert original_schema[
        "additionalProperties"
    ] is False