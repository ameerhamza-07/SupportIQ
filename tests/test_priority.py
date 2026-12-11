import pytest

from backend.services.priority import (
    detect_priority
)


@pytest.mark.parametrize(
    "text,intent,expected_priority",
    [

        (
            "What payment methods are available?",
            "check_payment_methods",
            "Low"
        ),

        (
            "Where is my order?",
            "track_order",
            "Medium"
        ),

        (
            "My payment keeps failing",
            "payment_issue",
            "High"
        ),

        (
            "My account has been hacked",
            None,
            "Critical"
        ),

        (
            "There is an unauthorized transaction",
            "review",
            "Critical"
        ),

        (
            "My battery exploded",
            None,
            "Critical"
        ),

        (
            "I have been charged twice",
            None,
            "High"
        ),

        (
            "My order issue is not urgent",
            "track_order",
            "Medium"
        ),

        (
            "Help me urgently",
            None,
            "High"
        ),

        (
            "My refund is still not resolved",
            "get_refund",
            "High"
        )
    ]
)
def test_priority_detection(
    text,
    intent,
    expected_priority
):

    result = detect_priority(
        text,
        intent
    )

    assert result["priority"] == (
        expected_priority
    )


def test_score_limit():

    result = detect_priority(
        "My account was hacked again. "
        "Money was deducted. Help urgently.",
        "payment_issue"
    )

    assert result["priority_score"] == 100


def test_critical_requires_review():

    result = detect_priority(
        "My account has been hacked"
    )

    assert result[
        "requires_priority_review"
    ] is True


def test_low_priority_sla():

    result = detect_priority(
        "What payment methods are available?",
        "check_payment_methods"
    )

    assert result["sla_minutes"] == 1440


def test_unknown_intent():

    result = detect_priority(
        "I need assistance",
        None
    )

    assert result["priority"] == "Medium"