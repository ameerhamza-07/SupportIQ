
import numpy as np

from dataclasses import dataclass


@dataclass(frozen=True)
class EscalationThresholds:

    min_confidence: float = 0.75

    min_margin: float = 0.15

    max_entropy: float = 0.60

    min_similarity: float = 0.50

    require_agreement: bool = True

    def __post_init__(self):

        values = [
            self.min_confidence,
            self.min_margin,
            self.max_entropy
        ]

        if any(not 0 <= v <= 1 for v in values):
            raise ValueError(
                "Probability thresholds must be between 0 and 1"
            )

        if not -1 <= self.min_similarity <= 1:
            raise ValueError(
                "Similarity threshold must be between -1 and 1"
            )


def extract_uncertainty_features(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.ndim == 1:
        probabilities = probabilities.reshape(1, -1)

    if probabilities.ndim != 2:
        raise ValueError("Expected a probability matrix")

    if probabilities.shape[1] < 2:
        raise ValueError("At least two classes are required")

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probability values")

    if np.any(probabilities < 0):
        raise ValueError("Negative probabilities")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6
    ):
        raise ValueError("Probabilities must sum to one")

    sorted_probs = np.sort(
        probabilities,
        axis=1
    )[:, ::-1]

    confidence = sorted_probs[:, 0]

    margin = (
        sorted_probs[:, 0] -
        sorted_probs[:, 1]
    )

    safe_probs = np.clip(
        probabilities,
        1e-12,
        1.0
    )

    entropy = -np.sum(
        probabilities * np.log(safe_probs),
        axis=1
    )

    normalized_entropy = np.clip(
        entropy / np.log(probabilities.shape[1]),
        0.0,
        1.0
    )

    return {
        "confidence": confidence,
        "margin": margin,
        "entropy": normalized_entropy
    }


def assess_reliability(
    intent,
    confidence,
    margin,
    entropy,
    max_similarity,
    secondary_intent,
    thresholds=None
):

    if thresholds is None:
        thresholds = EscalationThresholds()

    probability_values = [
        confidence,
        margin,
        entropy
    ]

    if any(not 0 <= v <= 1 for v in probability_values):
        raise ValueError("Invalid uncertainty features")

    if not -1 <= max_similarity <= 1:
        raise ValueError("Invalid similarity")

    reasons = []

    agreement = intent == secondary_intent

    if (
        intent == "contact_human_agent"
        or secondary_intent == "contact_human_agent"
    ):
        reasons.append("human_agent_requested")

    if max_similarity < thresholds.min_similarity:
        reasons.append("low_semantic_similarity")

    if confidence < thresholds.min_confidence:
        reasons.append("low_confidence")

    if margin < thresholds.min_margin:
        reasons.append("ambiguous_intent")

    if entropy > thresholds.max_entropy:
        reasons.append("high_entropy")

    if thresholds.require_agreement and not agreement:
        reasons.append("model_disagreement")

    return {
        "accepted": len(reasons) == 0,

        "requires_human_review": len(reasons) > 0,

        "possible_ood": (
            max_similarity < thresholds.min_similarity
        ),

        "model_agreement": agreement,

        "escalation_reasons": reasons
    }
