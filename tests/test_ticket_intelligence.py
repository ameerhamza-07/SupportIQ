from backend.services.ticket_intelligence import (
    analyze_ticket
)


def test_complete_ticket_output():

    result = analyze_ticket(
        "Please cancel my recent order."
    )

    required_fields = {

        "intent",
        "category",
        "confidence",
        "priority",
        "priority_score",
        "sentiment",
        "sentiment_confidence",
        "requires_human_review",
        "review_reasons",
        "sla_minutes"
    }

    assert required_fields.issubset(
        result.keys()
    )


def test_security_risk_escalation():

    result = analyze_ticket(
        "My account has been hacked."
    )

    assert result["priority"] == "Critical"

    assert result["requires_human_review"] is True

    assert "high_priority_ticket" in (
        result["review_reasons"]
    )


def test_financial_risk_escalation():

    result = analyze_ticket(
        "My payment failed but money was deducted."
    )

    assert result["priority"] in {
        "High",
        "Critical"
    }

    assert result["requires_human_review"] is True


def test_human_agent_request():

    result = analyze_ticket(
        "Can I speak to a human agent?"
    )

    assert result["requires_human_review"] is True


def test_empty_ticket():

    result = analyze_ticket("")

    assert result["intent"] is None

    assert result["sentiment"] == "Unknown"

    assert result["requires_human_review"] is True