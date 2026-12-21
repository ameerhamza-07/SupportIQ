
from math import ceil

from backend.services.llm_service_config import (
    DEFAULT_LLM_SERVICE_CONFIG
)


def estimate_tokens(text: str) -> int:

    if not isinstance(text, str):

        raise TypeError(
            "Token estimation requires a string."
        )

    if not text:

        return 0

    # Approximation based on UTF-8 byte length.

    return ceil(
        len(text.encode("utf-8")) / 3
    )


def evaluate_token_budget(
    prompt,
    system_instruction,
    max_output_tokens,
    config=DEFAULT_LLM_SERVICE_CONFIG
):

    if (
        type(max_output_tokens) is not int
        or max_output_tokens <= 0
    ):

        raise ValueError(
            "Output token limit must be positive."
        )

    prompt_tokens = estimate_tokens(prompt)

    system_tokens = estimate_tokens(
        system_instruction
    )

    estimated_input_tokens = (
        prompt_tokens
        + system_tokens
        + config.schema_token_reserve
    )

    input_within_budget = (
        estimated_input_tokens
        <= config.max_input_tokens
    )

    output_within_budget = (
        max_output_tokens
        <= config.max_output_tokens
    )

    return {
        "prompt_tokens_estimated": prompt_tokens,
        "system_tokens_estimated": system_tokens,
        "schema_token_reserve": (
            config.schema_token_reserve
        ),
        "input_tokens_estimated": (
            estimated_input_tokens
        ),
        "max_output_tokens": max_output_tokens,
        "estimated_total_budget": (
            estimated_input_tokens
            + max_output_tokens
        ),
        "input_token_limit": (
            config.max_input_tokens
        ),
        "output_token_limit": (
            config.max_output_tokens
        ),
        "within_budget": (
            input_within_budget
            and output_within_budget
        ),
        "estimation_method": "utf8_bytes_divided_by_3"
    }
