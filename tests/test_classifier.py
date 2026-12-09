from backend.services.classifier import classify_ticket


def test_refund():

    assert classify_ticket("I want a refund") == \
        "Refund and Cancellation"


def test_payment():

    assert classify_ticket("My payment failed") == \
        "Billing and Payment"


def test_general():

    assert classify_ticket("Hello") == \
        "General Inquiry"