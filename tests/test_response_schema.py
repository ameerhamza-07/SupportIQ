
import pytest

from pydantic import ValidationError

from backend.services.response_schema import (
    SupportResponse
)


def valid_payload():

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


def test_valid_response():

    response = SupportResponse.model_validate(
        valid_payload()
    )

    assert response.citations == ["S1"]

    assert response.evidence_sufficient is True


def test_valid_escalation():

    response = SupportResponse(
        answer="A support agent needs to review this.",
        citations=[],
        evidence_sufficient=False,
        requires_human_review=True,
        escalation_reason="Insufficient policy evidence."
    )

    assert response.requires_human_review is True


@pytest.mark.parametrize(
    "changes",
    [
        {"answer": ""},
        {"answer": "   "},
        {"citations": []},
        {"citations": ["S1", "S1"]},
        {"citations": ["INVALID"]},
        {"evidence_sufficient": False},
        {"requires_human_review": True},
        {"escalation_reason": "Unexpected reason"},
        {"evidence_sufficient": "true"},
        {"unexpected_field": "value"}
    ]
)
def test_invalid_response(changes):

    payload = valid_payload()

    payload.update(changes)

    with pytest.raises(ValidationError):

        SupportResponse.model_validate(
            payload
        )


def test_missing_required_field():

    payload = valid_payload()

    del payload["escalation_reason"]

    with pytest.raises(ValidationError):

        SupportResponse.model_validate(
            payload
        )
