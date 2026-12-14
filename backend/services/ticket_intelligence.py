
import logging

from backend.services.classifier import (
    classify_ticket
)

from backend.services.semantic_classifier import (
    classify_semantic
)

from backend.services.priority import (
    detect_priority
)

from backend.services.sentiment import (
    analyze_sentiment
)


logger = logging.getLogger(__name__)


def analyze_ticket(text, classifier_backend="semantic"):

    if classifier_backend not in {
        "semantic",
        "tfidf"
    }:

        raise ValueError(
            "Unsupported classifier backend"
        )

    # Intent classification.
    try:

        if classifier_backend == "semantic":

            classification = classify_semantic(
                text
            )

        else:

            classification = classify_ticket(
                text
            )

    except Exception:

        logger.exception(
            "Intent classification service failed"
        )

        classification = {

            "intent": None,

            "category": None,

            "confidence": None,

            "requires_human_review": True,

            "escalation_reason": (
                "classification_service_error"
            ),

            "escalation_reasons": [
                "classification_service_error"
            ],

            "similar_tickets": []
        }

    classification_review = bool(

        classification["requires_human_review"]
    )

    trusted_intent = (

        classification["intent"]

        if not classification_review

        else None
    )

    # Never use an uncertain intent for priority rules.
    priority = detect_priority(

        text=text,

        intent=trusted_intent
    )

    # Sentiment failure must not prevent escalation.
    sentiment_failed = False

    try:

        sentiment = analyze_sentiment(text)

    except Exception:

        logger.exception(
            "Sentiment analysis service failed"
        )

        sentiment_failed = True

        sentiment = {

            "sentiment": "Unknown",

            "sentiment_confidence": None,

            "sentiment_scores": {}
        }

    review_reasons = list(

        classification.get(
            "escalation_reasons",
            []
        )
    )

    primary_reason = classification.get(
        "escalation_reason"
    )

    if primary_reason and primary_reason not in review_reasons:

        review_reasons.append(primary_reason)

    if priority["requires_priority_review"]:

        review_reasons.append(
            "high_priority_ticket"
        )

    if sentiment_failed:

        review_reasons.append(
            "sentiment_service_error"
        )

    requires_human_review = (

        classification_review

        or priority["requires_priority_review"]

        or sentiment_failed
    )

    return {

        **classification,

        **priority,

        **sentiment,

        "classifier_backend": classifier_backend,

        "trusted_intent": trusted_intent,

        "requires_human_review": requires_human_review,

        "review_reasons": list(
            dict.fromkeys(review_reasons)
        )
    }
