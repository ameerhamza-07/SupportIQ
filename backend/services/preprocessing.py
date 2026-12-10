
"""Text preprocessing utilities for SupportIQ."""

import re
import unicodedata


PLACEHOLDER_PATTERN = re.compile(
    r"\{\{[^{}]+\}\}|\{[^{}]+\}"
)


CONTRACTIONS = {
    "can't": "cannot",
    "won't": "will not",
    "shan't": "shall not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "shouldn't": "should not"
}


CONTRACTION_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(word)
        for word in CONTRACTIONS
    )
    + r")\b"
)


def normalize_unicode(text: str) -> str:
    """Normalize Unicode characters."""

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("’", "'")
    text = text.replace("‘", "'")
    text = text.replace("“", '"')
    text = text.replace("”", '"')

    return text


def normalize_placeholders(text: str) -> str:
    """Convert template placeholders into tokens."""

    def replace_placeholder(match):

        content = match.group(0).strip("{}")

        content = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            content
        )

        content = content.strip("_").lower()

        return f" {content} "

    return PLACEHOLDER_PATTERN.sub(
        replace_placeholder,
        text
    )


def expand_contractions(text: str) -> str:
    """Expand common negative contractions."""

    return CONTRACTION_PATTERN.sub(
        lambda match: CONTRACTIONS[match.group(0)],
        text
    )


def preprocess_text(text: str) -> str:
    """Normalize customer text for ML classification."""

    if not isinstance(text, str):
        return ""

    text = normalize_unicode(text)

    text = normalize_placeholders(text)

    text = text.lower()

    text = expand_contractions(text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()
