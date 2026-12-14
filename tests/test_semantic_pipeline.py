
import pytest

from backend.services import ticket_intelligence

from backend.services.ticket_intelligence import (
    analyze_ticket
)


def test_semantic_pipeline():

    result = analyze_ticket(

        "Which payment methods do you accept?",

        classifier_backend="semantic"
    )

    assert result["classifier_backend"] == "semantic"

    assert "priority" in result

    assert "sentiment" in result

    assert "trusted_intent" in result


def test_financial_risk_escalation():

    result = analyze_ticket(

        "My payment failed but money was deducted.",

        classifier_backend="semantic"
    )

    assert result["priority"] in {
        "High",
        "Critical"
    }

    assert result["requires_human_review"] is True


def test_critical_safety_escalation():

    result = analyze_ticket(

        "The battery exploded while charging.",

        classifier_backend="semantic"
    )

    assert result["priority"] == "Critical"

    assert result["requires_human_review"] is True


def test_ood_has_no_trusted_intent():

    result = analyze_ticket(

        "Write a Python program to sort an array.",

        classifier_backend="semantic"
    )

    assert result["trusted_intent"] is None

    assert result["requires_human_review"] is True


def test_classifier_failure(monkeypatch):

    def broken_classifier(text):

        raise RuntimeError("Model unavailable")

    monkeypatch.setattr(

        ticket_intelligence,

        "classify_semantic",

        broken_classifier
    )

    result = analyze_ticket(

        "Where is my order?",

        classifier_backend="semantic"
    )

    assert result["trusted_intent"] is None

    assert result["requires_human_review"] is True

    assert (

        "classification_service_error"

        in result["review_reasons"]
    )


def test_sentiment_failure(monkeypatch):

    def broken_sentiment(text):

        raise RuntimeError("Sentiment unavailable")

    monkeypatch.setattr(

        ticket_intelligence,

        "analyze_sentiment",

        broken_sentiment
    )

    result = analyze_ticket(

        "Please send my invoice.",

        classifier_backend="semantic"
    )

    assert result["sentiment"] == "Unknown"

    assert result["requires_human_review"] is True

    assert (

        "sentiment_service_error"

        in result["review_reasons"]
    )


def test_invalid_backend():

    with pytest.raises(ValueError):

        analyze_ticket(

            "Track my order",

            classifier_backend="invalid"
        )
