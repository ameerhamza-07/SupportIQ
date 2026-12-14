
import json
import pytest

from backend.services.semantic_classifier import (
    classify_semantic,
    load_semantic_classifier
)


@pytest.mark.parametrize(
    "text",
    ["", "   ", None]
)
def test_empty_input(text):

    result = classify_semantic(text)

    assert result["intent"] is None

    assert result["accepted"] is False

    assert result["requires_human_review"] is True


def test_artifact_loading():

    artifacts = load_semantic_classifier()

    assert artifacts["embeddings"].shape[1] == 384

    assert len(artifacts["model"].classes_) == 27


def test_model_cache():

    assert (
        load_semantic_classifier()
        is load_semantic_classifier()
    )


def test_prediction_structure():

    result = classify_semantic(
        "Which payment methods do you accept?"
    )

    required_fields = {

        "intent",

        "category",

        "confidence",

        "margin",

        "entropy",

        "max_similarity",

        "knn_intent",

        "accepted",

        "requires_human_review",

        "similar_tickets"
    }

    assert required_fields.issubset(result)


def test_probability_ranges():

    result = classify_semantic(
        "Please cancel my order."
    )

    for key in [
        "confidence",
        "margin",
        "entropy",
        "knn_vote_share"
    ]:

        assert 0 <= result[key] <= 1

    assert -1 <= result["max_similarity"] <= 1


def test_retrieval_count():

    result = classify_semantic(

        "Where is my shipment?",

        top_k=3
    )

    assert len(result["similar_tickets"]) == 3


def test_similarity_order():

    result = classify_semantic(
        "Where is my shipment?"
    )

    scores = [

        row["similarity"]

        for row in result["similar_tickets"]
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_human_agent_request():

    result = classify_semantic(
        "I want to speak to a real person."
    )

    assert result["requires_human_review"] is True

    assert result["accepted"] is False


def test_known_ood_request():

    result = classify_semantic(
        "Write a Python program to sort an array."
    )

    assert result["accepted"] is False

    assert result["requires_human_review"] is True


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 2.5]
)
def test_invalid_top_k(top_k):

    with pytest.raises(ValueError):

        classify_semantic(

            "Track my order",

            top_k=top_k
        )


def test_json_serialization():

    result = classify_semantic(
        "Send me my invoice."
    )

    serialized = json.dumps(
        result,
        allow_nan=False
    )

    assert isinstance(serialized, str)


def test_acceptance_consistency():

    result = classify_semantic(
        "I need my money back."
    )

    assert result["accepted"] == (

        not result["requires_human_review"]
    )

