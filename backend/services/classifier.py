import json

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from backend.services.preprocessing import (
    preprocess_text
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"


@lru_cache(maxsize=1)
def load_classifier():

    pipeline = joblib.load(
        MODELS_DIR / "intent_classifier.joblib"
    )

    with open(
        MODELS_DIR / "intent_to_category.json",
        "r",
        encoding="utf-8"
    ) as file:

        intent_to_category = json.load(file)

    with open(
        MODELS_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if set(pipeline.classes_) != set(intent_to_category):

        raise ValueError(
            "Model classes and category mapping do not match."
        )

    return pipeline, intent_to_category, metadata


def classify_ticket(text):

    result = {

        "intent": None,

        "category": None,

        "confidence": None,

        "second_intent": None,

        "margin": None,

        "requires_human_review": True,

        "escalation_reason": None
    }

    cleaned_text = preprocess_text(text)

    if not cleaned_text:

        result["escalation_reason"] = "empty_input"

        return result

    pipeline, mapping, metadata = load_classifier()

    confidence_threshold = metadata[
        "confidence_threshold"
    ]

    margin_threshold = metadata[
        "margin_threshold"
    ]

    feature_vector = (
        pipeline.named_steps["features"]
        .transform([cleaned_text])
    )

    if feature_vector.nnz == 0:

        result["escalation_reason"] = (
            "unknown_vocabulary"
        )

        return result

    classifier = pipeline.named_steps[
        "classifier"
    ]

    probabilities = classifier.predict_proba(
        feature_vector
    )[0]

    ranked_indices = np.argsort(
        probabilities
    )[::-1]

    best_index = ranked_indices[0]

    second_index = ranked_indices[1]

    intent = str(
        classifier.classes_[best_index]
    )

    confidence = float(
        probabilities[best_index]
    )

    margin = float(
        probabilities[best_index]
        - probabilities[second_index]
    )

    result.update({

        "intent": intent,

        "category": mapping[intent],

        "confidence": round(confidence, 4),

        "second_intent": str(
            classifier.classes_[second_index]
        ),

        "margin": round(margin, 4)
    })

    if intent == "contact_human_agent":

        result["escalation_reason"] = (
            "human_agent_requested"
        )

    elif confidence < confidence_threshold:

        result["escalation_reason"] = (
            "low_confidence"
        )

    elif margin < margin_threshold:

        result["escalation_reason"] = (
            "ambiguous_intent"
        )

    else:

        result["requires_human_review"] = False

    return result