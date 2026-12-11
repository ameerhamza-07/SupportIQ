import pytest

from backend.services.sentiment import (
    analyze_sentiment,
    load_sentiment_model
)


@pytest.mark.parametrize(
    "text",
    ["", "   ", None]
)
def test_empty_sentiment_input(text):

    result = analyze_sentiment(text)

    assert result["sentiment"] == "Unknown"

    assert result["sentiment_confidence"] is None

    assert result["sentiment_scores"] == {}


def test_sentiment_output():

    result = analyze_sentiment(
        "Please help me with my order."
    )

    assert result["sentiment"] in {
        "Positive",
        "Negative",
        "Neutral"
    }

    assert (
        0 <= result["sentiment_confidence"] <= 1
    )

    assert set(result["sentiment_scores"]) == {
        "Positive",
        "Negative",
        "Neutral"
    }

    assert abs(
        sum(result["sentiment_scores"].values()) - 1
    ) < 0.001


def test_positive_sentiment():

    result = analyze_sentiment(
        "I absolutely love your excellent service!"
    )

    assert result["sentiment"] == "Positive"


def test_negative_sentiment():

    result = analyze_sentiment(
        "This is terrible. I am extremely disappointed."
    )

    assert result["sentiment"] == "Negative"


def test_model_caching():

    tokenizer1, model1 = load_sentiment_model()

    tokenizer2, model2 = load_sentiment_model()

    assert tokenizer1 is tokenizer2

    assert model1 is model2