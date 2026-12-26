
import re


MAX_CLAIMS = 12


def extract_claims(
    answer: str,
    max_claims: int = MAX_CLAIMS
):

    if not isinstance(answer, str):

        raise TypeError(
            "Answer must be a string."
        )

    if type(max_claims) is not int or max_claims <= 0:

        raise ValueError(
            "Maximum claims must be positive."
        )

    answer = answer.strip()

    if not answer:

        return []

    # Normalize whitespace without changing wording.

    answer = re.sub(
        r"\s+",
        " ",
        answer
    )

    # Conservative sentence segmentation.

    sentences = re.split(
        r"(?<=[.!?])\s+",
        answer
    )

    claims = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:

            continue

        # Keep conditional and causal clauses intact.
        # Split only selected contrastive clauses.

        parts = re.split(
            r",\s+(?:though|whereas)\s+",
            sentence,
            flags=re.IGNORECASE
        )

        for part in parts:

            claim = part.strip()

            if not claim:

                continue

            if claim[-1] not in ".!?":

                claim += "."

            claim = (
                claim[0].upper()
                + claim[1:]
            )

            claims.append(claim)

    # Do not silently discard unchecked claims.

    if len(claims) > max_claims:

        raise ValueError(
            "Answer exceeds maximum claim count."
        )

    return claims
