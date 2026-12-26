
import re
import unicodedata

from decimal import Decimal


NUMBER_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\b"
)

UNIT_PATTERNS = {
    "business_days": r"\bbusiness days?\b",
    "calendar_days": r"\bcalendar days?\b",
    "hours": r"\bhours?\b",
    "minutes": r"\bminutes?\b",
    "weeks": r"\bweeks?\b",
    "months": r"\bmonths?\b",
    "rupees": r"₹|\brupees?\b|\binr\b",
    "percentage": r"%|\bpercent\b"
}

NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|cannot|no|without)\b"
)

POLICY_QUALIFIERS = (
    "eligible",
    "approved",
    "after approval",
    "before dispatch",
    "after dispatch",
    "may",
    "normally",
    "subject to",
    "if",
    "unless",
    "within",
    "require",
    "required",
    "only"
)


def normalize_statement(text):

    if not isinstance(text, str):

        raise TypeError(
            "Statement must be a string."
        )

    text = unicodedata.normalize(
        "NFKC",
        text
    ).casefold()

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text.rstrip(".!?")


def split_policy_sentences(text):

    if not isinstance(text, str):

        raise TypeError(
            "Policy text must be a string."
        )

    return [
        sentence.strip()

        for sentence in re.split(
            r"(?<=[.!?])\s+|\n+",
            text
        )

        if sentence.strip()
    ]


def is_exact_statement(claim, premise):

    normalized_claim = normalize_statement(
        claim
    )

    return bool(normalized_claim) and (
        normalized_claim
        == normalize_statement(premise)
    )


def extract_numbers(text):

    return {
        Decimal(value)

        for value in NUMBER_PATTERN.findall(
            normalize_statement(text)
        )
    }


def extract_units(text):

    text = normalize_statement(text)

    return {
        unit

        for unit, pattern in UNIT_PATTERNS.items()

        if re.search(pattern, text)
    }


def contains_phrase(text, phrase):

    return bool(
        re.search(
            r"\b" + re.escape(phrase) + r"\b",
            text
        )
    )


def check_policy_consistency(
    claim,
    premise
):

    claim_text = normalize_statement(claim)

    premise_text = normalize_statement(premise)

    reasons = []

    claim_numbers = extract_numbers(claim)

    premise_numbers = extract_numbers(premise)

    if claim_numbers != premise_numbers:

        reasons.append(
            "numeric_mismatch"
        )

    claim_units = extract_units(claim)

    premise_units = extract_units(premise)

    if claim_units != premise_units:

        reasons.append(
            "unit_mismatch"
        )

    claim_negation = bool(
        NEGATION_PATTERN.search(claim_text)
    )

    premise_negation = bool(
        NEGATION_PATTERN.search(premise_text)
    )

    if claim_negation != premise_negation:

        reasons.append(
            "negation_mismatch"
        )

    missing_qualifiers = [

        qualifier

        for qualifier in POLICY_QUALIFIERS

        if contains_phrase(
            premise_text,
            qualifier
        )

        and not contains_phrase(
            claim_text,
            qualifier
        )
    ]

    if missing_qualifiers:

        reasons.append(
            "policy_qualifier_missing"
        )

    return {
        "consistent": not reasons,

        "reasons": reasons,

        "claim_numbers": sorted(
            str(value)
            for value in claim_numbers
        ),

        "premise_numbers": sorted(
            str(value)
            for value in premise_numbers
        ),

        "claim_units": sorted(claim_units),

        "premise_units": sorted(premise_units),

        "missing_qualifiers": (
            missing_qualifiers
        )
    }
