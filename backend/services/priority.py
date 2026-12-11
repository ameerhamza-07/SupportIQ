import re

from backend.services.preprocessing import preprocess_text


# Base scores for all 27 supported intents

INTENT_BASE_SCORES = {

    # Low priority
    "check_invoice": 10,
    "check_payment_methods": 10,
    "check_refund_policy": 10,
    "check_cancellation_fee": 10,
    "delivery_options": 10,
    "delivery_period": 10,
    "newsletter_subscription": 10,
    "review": 10,
    "get_invoice": 10,

    # Medium priority
    "create_account": 30,
    "edit_account": 30,
    "switch_account": 30,
    "delete_account": 30,
    "recover_password": 30,
    "registration_problems": 30,
    "place_order": 30,
    "cancel_order": 30,
    "change_order": 30,
    "track_order": 30,
    "get_refund": 30,
    "track_refund": 30,
    "set_up_shipping_address": 30,
    "change_shipping_address": 30,
    "contact_customer_service": 30,
    "contact_human_agent": 30,

    # High priority
    "complaint": 50,
    "payment_issue": 50
}


# Risk indicator patterns

SECURITY_PATTERN = re.compile(
    r"\b("
    r"hacked|"
    r"account compromised|"
    r"unauthorized transaction|"
    r"unauthorised transaction|"
    r"unauthorized payment|"
    r"unauthorised payment|"
    r"fraudulent transaction|"
    r"stolen card|"
    r"identity theft|"
    r"account takeover|"
    r"someone accessed my account"
    r")\b"
)


SAFETY_PATTERN = re.compile(
    r"\b("
    r"caught fire|"
    r"electric shock|"
    r"battery exploded|"
    r"burning smell|"
    r"serious injury"
    r")\b"
)


URGENCY_PATTERN = re.compile(
    r"\b("
    r"urgent|urgently|asap|"
    r"immediately|emergency|"
    r"right now|cannot wait"
    r")\b"
)


FINANCIAL_PATTERN = re.compile(
    r"\b("
    r"money was deducted|"
    r"money deducted|"
    r"amount deducted|"
    r"amount was deducted|"
    r"charged twice|"
    r"double charged|"
    r"duplicate payment|"
    r"payment deducted|"
    r"money debited|"
    r"refund not received"
    r")\b"
)


REPEATED_PATTERN = re.compile(
    r"\b("
    r"again|"
    r"multiple times|"
    r"several times|"
    r"still not resolved|"
    r"repeatedly|"
    r"no response|"
    r"waiting for days"
    r")\b"
)


SLA_MINUTES = {
    "Critical": 15,
    "High": 60,
    "Medium": 240,
    "Low": 1440
}


def detect_priority(text, intent=None):

    cleaned_text = preprocess_text(text)

    score = INTENT_BASE_SCORES.get(
        intent, 30
    )

    reasons = [
        f"base_intent_score:{score}"
    ]

    # Security and safety overrides

    if SECURITY_PATTERN.search(cleaned_text):

        score = 100

        reasons.append(
            "security_risk_detected"
        )

    if SAFETY_PATTERN.search(cleaned_text):

        score = 100

        reasons.append(
            "safety_risk_detected"
        )

    # Remove common urgency negations

    urgency_text = re.sub(
        r"\b(not urgent|not very urgent|"
        r"no urgency|not an emergency)\b",
        "",
        cleaned_text
    )

    if URGENCY_PATTERN.search(urgency_text):

        score += 20

        reasons.append(
            "urgency_detected"
        )

    if FINANCIAL_PATTERN.search(cleaned_text):

        score += 35

        reasons.append(
            "financial_impact_detected"
        )

    if REPEATED_PATTERN.search(cleaned_text):

        score += 20

        reasons.append(
            "repeated_issue_detected"
        )

    score = min(score, 100)

    # Convert numerical score to priority

    if score >= 80:
        priority = "Critical"

    elif score >= 50:
        priority = "High"

    elif score >= 25:
        priority = "Medium"

    else:
        priority = "Low"

    return {
        "priority": priority,

        "priority_score": score,

        "priority_reasons": reasons,

        "sla_minutes": SLA_MINUTES[priority],

        "requires_priority_review":
            priority in {"High", "Critical"}
    }