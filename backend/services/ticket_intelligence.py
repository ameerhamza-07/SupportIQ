from backend.services.classifier import (
    classify_ticket
)

from backend.services.priority import (
    detect_priority
)

from backend.services.sentiment import (
    analyze_sentiment
)


def analyze_ticket(text):

    classification = classify_ticket(text)

    trusted_intent = (

        classification["intent"]

        if not classification["requires_human_review"]

        else None
    )

    priority_result = detect_priority(
        text=text,
        intent=trusted_intent
    )

    sentiment_result = analyze_sentiment(text)

    requires_human_review = (

        classification["requires_human_review"]

        or

        priority_result["requires_priority_review"]
    )

    review_reasons = []

    if classification["escalation_reason"]:

        review_reasons.append(
            classification["escalation_reason"]
        )

    if priority_result["requires_priority_review"]:

        review_reasons.append(
            "high_priority_ticket"
        )

    return {

        **classification,

        **priority_result,

        **sentiment_result,

        "requires_human_review":
            requires_human_review,

        "review_reasons":
            review_reasons
    }