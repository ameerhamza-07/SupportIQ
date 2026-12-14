
import numpy as np
import pytest

from backend.services.ood_detection import (
    EscalationThresholds,
    extract_uncertainty_features,
    assess_reliability
)


def test_confidence_and_margin():

    result = extract_uncertainty_features(
        [0.8, 0.15, 0.05]
    )

    assert np.isclose(
        result["confidence"][0],
        0.8
    )

    assert np.isclose(
        result["margin"][0],
        0.65
    )


def test_uniform_entropy():

    result = extract_uncertainty_features(
        [0.25, 0.25, 0.25, 0.25]
    )

    assert np.isclose(
        result["entropy"][0],
        1.0
    )


def test_certain_entropy():

    result = extract_uncertainty_features(
        [1.0, 0.0, 0.0]
    )

    assert np.isclose(
        result["entropy"][0],
        0.0
    )


def test_batch_features():

    result = extract_uncertainty_features([

        [0.8, 0.1, 0.1],

        [0.4, 0.35, 0.25]
    ])

    assert result["confidence"].shape == (2,)

    assert result["margin"].shape == (2,)

    assert result["entropy"].shape == (2,)


@pytest.mark.parametrize(

    "probabilities",

    [

        [0.8, 0.8],

        [-0.1, 1.1],

        [np.nan, 0.5],

        [1.0]
    ]
)
def test_invalid_probabilities(probabilities):

    with pytest.raises(ValueError):

        extract_uncertainty_features(
            probabilities
        )


def valid_prediction(**overrides):

    values = {

        "intent": "track_order",

        "confidence": 0.95,

        "margin": 0.85,

        "entropy": 0.10,

        "max_similarity": 0.85,

        "secondary_intent": "track_order"
    }

    values.update(overrides)

    return assess_reliability(**values)


def test_accept_reliable_prediction():

    result = valid_prediction()

    assert result["accepted"] is True

    assert result["requires_human_review"] is False


def test_low_similarity():

    result = valid_prediction(
        max_similarity=0.25
    )

    assert result["accepted"] is False

    assert result["possible_ood"] is True

    assert (
        "low_semantic_similarity"
        in result["escalation_reasons"]
    )


def test_low_confidence():

    result = valid_prediction(
        confidence=0.40
    )

    assert (
        "low_confidence"
        in result["escalation_reasons"]
    )


def test_low_margin():

    result = valid_prediction(
        margin=0.05
    )

    assert (
        "ambiguous_intent"
        in result["escalation_reasons"]
    )


def test_high_entropy():

    result = valid_prediction(
        entropy=0.90
    )

    assert (
        "high_entropy"
        in result["escalation_reasons"]
    )


def test_model_disagreement():

    result = valid_prediction(
        secondary_intent="delivery_period"
    )

    assert result["accepted"] is False

    assert (
        "model_disagreement"
        in result["escalation_reasons"]
    )


def test_optional_agreement():

    thresholds = EscalationThresholds(
        require_agreement=False
    )

    result = valid_prediction(

        secondary_intent="delivery_period",

        thresholds=thresholds
    )

    assert result["accepted"] is True


@pytest.mark.parametrize(

    "overrides",

    [

        {"intent": "contact_human_agent"},

        {"secondary_intent": "contact_human_agent"}
    ]
)
def test_human_agent_escalation(overrides):

    result = valid_prediction(**overrides)

    assert result["accepted"] is False

    assert (
        "human_agent_requested"
        in result["escalation_reasons"]
    )


def test_multiple_escalation_reasons():

    result = valid_prediction(

        confidence=0.30,

        margin=0.01,

        entropy=0.95,

        max_similarity=0.20,

        secondary_intent="get_refund"
    )

    assert len(
        result["escalation_reasons"]
    ) == 5


def test_invalid_threshold():

    with pytest.raises(ValueError):

        EscalationThresholds(
            min_confidence=1.5
        )
