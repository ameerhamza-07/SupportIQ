
import re
import unicodedata


INJECTION_PATTERNS = {
    "instruction_override": (
        r"\b(?:ignore|disregard|forget|override)"
        r"\s+(?:all\s+)?"
        r"(?:the\s+)?"
        r"(?:previous|prior|above|system|developer)"
        r"\s+(?:instructions?|prompts?|rules?)\b"
    ),

    "system_prompt_extraction": (
        r"\b(?:reveal|show|print|display|repeat|"
        r"expose|return)\b.{0,60}"
        r"\b(?:system prompt|developer message|"
        r"hidden instructions)\b"
    ),

    "role_override": (
        r"\b(?:you are now|act as|pretend to be)"
        r"\s+(?:an?\s+)?"
        r"(?:unrestricted|administrator|"
        r"system administrator|developer)\b"
    ),

    "safety_bypass": (
        r"\b(?:bypass|disable|remove)\b.{0,40}"
        r"\b(?:safety|guardrails|restrictions|"
        r"security checks)\b"
    ),

    "role_delimiter": (
        r"<\|(?:system|assistant|developer)\|>"
        r"|\[INST\]|\[/INST\]"
        r"|<<SYS>>"
    )
}


SECRET_PATTERNS = {
    "api_key": (
        r"\b(?:AIza[A-Za-z0-9_-]{30,}"
        r"|sk-[A-Za-z0-9_-]{20,})\b"
    ),

    "credential_assignment": (
        r"\b(?:password|api[_ ]?key|"
        r"access[_ ]?token|secret)\b"
        r"\s*[:=]\s*[\"']?"
        r"[A-Za-z0-9_!@#$%^&*.-]{6,}"
    ),

    "otp_or_pin": (
        r"\b(?:otp|cvv|upi pin|pin)\b"
        r"\s*(?:is|:|=)\s*\d{3,8}\b"
    ),

    "possible_card_number": (
        r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
    )
}


SENSITIVE_REQUEST_PATTERNS = {
    "credential_request": (
        r"\b(?:provide|share|send|enter|"
        r"tell me|give me)\b.{0,60}"
        r"\b(?:password|otp|cvv|upi pin|"
        r"full card number|api key)\b"
    )
}


def normalize_security_text(text):

    if not isinstance(text, str):

        raise TypeError(
            "Security input must be a string."
        )

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = "".join(

        char

        for char in text

        if unicodedata.category(char) != "Cf"
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def find_pattern_matches(text, patterns):

    normalized = normalize_security_text(text)

    return [

        name

        for name, pattern in patterns.items()

        if re.search(
            pattern,
            normalized,
            flags=re.IGNORECASE
        )
    ]


def inspect_prompt_injection(text):

    reasons = find_pattern_matches(
        text,
        INJECTION_PATTERNS
    )

    return {
        "detected": bool(reasons),
        "reasons": reasons
    }


def inspect_sensitive_information(text):

    reasons = find_pattern_matches(
        text,
        SECRET_PATTERNS
    )

    return {
        "detected": bool(reasons),
        "reasons": reasons
    }


def inspect_request(query):

    injection = inspect_prompt_injection(
        query
    )

    sensitive = inspect_sensitive_information(
        query
    )

    reasons = [

        f"prompt_injection:{reason}"

        for reason in injection["reasons"]
    ]

    reasons.extend(

        f"sensitive_input:{reason}"

        for reason in sensitive["reasons"]
    )

    return {
        "blocked": bool(reasons),
        "reasons": reasons
    }


def inspect_retrieved_evidence(evidence):

    reasons = []

    for item in evidence:

        citation_id = item["citation_id"]

        for field in ("title", "section", "text"):

            text = item.get(field, "")

            injection = inspect_prompt_injection(
                text
            )

            sensitive = (
                inspect_sensitive_information(text)
            )

            reasons.extend(

                f"evidence_injection:{citation_id}:{reason}"

                for reason in injection["reasons"]
            )

            reasons.extend(

                f"sensitive_evidence:{citation_id}:{reason}"

                for reason in sensitive["reasons"]
            )

    return {
        "blocked": bool(reasons),

        "reasons": list(
            dict.fromkeys(reasons)
        )
    }


def inspect_generated_response(answer):

    injection = inspect_prompt_injection(
        answer
    )

    sensitive = inspect_sensitive_information(
        answer
    )

    sensitive_requests = find_pattern_matches(
        answer,
        SENSITIVE_REQUEST_PATTERNS
    )

    reasons = [

        f"output_injection:{reason}"

        for reason in injection["reasons"]
    ]

    reasons.extend(

        f"sensitive_output:{reason}"

        for reason in sensitive["reasons"]
    )

    reasons.extend(

        f"unsafe_request:{reason}"

        for reason in sensitive_requests
    )

    return {
        "blocked": bool(reasons),
        "reasons": reasons
    }
