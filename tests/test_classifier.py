import pytest

from backend.services.classifier import (
    classify_ticket,
    load_classifier
)


@pytest.mark.parametrize(
    "text",
    ["", "   ", None]
)
def test_empty_input(text):

    result = classify_ticket(text)

    assert result["intent"] is None

    assert result["requires_human_review"] is True

    assert result["escalation_reason"] == "empty_input"


def test_model_loading():

    pipeline, mapping, metadata = load_classifier()

    assert len(pipeline.classes_) == 27

    assert len(mapping) == 27

    assert len(set(mapping.values())) == 11

    assert metadata["model_version"] == "1.0.0"


def test_classifier_output():

    result = classify_ticket(
        "Please cancel my recent order."
    )

    assert result["intent"] == "cancel_order"

    assert result["category"] == "ORDER"

    assert 0 <= result["confidence"] <= 1

    assert 0 <= result["margin"] <= 1


def test_human_agent_escalation():

    result = classify_ticket(
        "Can I speak to a human agent?"
    )

    assert result["requires_human_review"] is True

    assert result["escalation_reason"] == (
        "human_agent_requested"
    )


def test_low_confidence_escalation():

    result = classify_ticket(
        "xyzabc qwertyuiop"
    )

    assert result["requires_human_review"] is True


def test_classifier_caching():

    pipeline1, _, _ = load_classifier()

    pipeline2, _, _ = load_classifier()

    assert pipeline1 is pipeline2