
import pytest

from backend.services.preprocessing import preprocess_text


@pytest.mark.parametrize(
    "original, expected",
    [
        (
            "   I NEED A REFUND!!!   ",
            "i need a refund!!!"
        ),
        (
            "I can't track my order.",
            "i cannot track my order."
        ),
        (
            "Please cancel {{Order Number}}",
            "please cancel order_number"
        ),
        (
            "I do NOT want a refund.",
            "i do not want a refund."
        ),
        (
            "I     need    help",
            "i need help"
        ),
        (
            "I can’t access my account.",
            "i cannot access my account."
        ),
        (
            "Payment failed with error code 404.",
            "payment failed with error code 404."
        ),
        (
            "Track {Order Number}",
            "track order_number"
        ),
        ("", ""),
        ("   ", ""),
        (None, ""),
        (12345, "")
    ]
)
def test_preprocess_text(original, expected):

    assert preprocess_text(original) == expected


def test_preprocessing_idempotence():

    text = "I CAN'T track {{Order Number}}."

    processed = preprocess_text(text)

    assert preprocess_text(processed) == processed
