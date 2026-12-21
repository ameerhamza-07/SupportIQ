
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class LLMServiceConfig:

    max_input_tokens: int = 4096

    max_output_tokens: int = 512

    max_evidence_chunks: int = 3

    max_attempts: int = 3

    base_retry_delay: float = 1.0

    max_retry_delay: float = 4.0

    jitter_seconds: float = 0.25

    schema_token_reserve: int = 512

    def __post_init__(self):

        integer_fields = (
            "max_input_tokens",
            "max_output_tokens",
            "max_evidence_chunks",
            "max_attempts",
            "schema_token_reserve"
        )

        for name in integer_fields:

            value = getattr(self, name)

            if type(value) is not int or value <= 0:

                raise ValueError(
                    f"{name} must be a positive integer."
                )

        delay_fields = (
            "base_retry_delay",
            "max_retry_delay",
            "jitter_seconds"
        )

        for name in delay_fields:

            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0
            ):

                raise ValueError(
                    f"{name} must be finite and non-negative."
                )

        if self.base_retry_delay > self.max_retry_delay:

            raise ValueError(
                "Base retry delay exceeds maximum delay."
            )

        if self.max_attempts > 5:

            raise ValueError(
                "Maximum attempts cannot exceed 5."
            )

        if self.max_evidence_chunks > 10:

            raise ValueError(
                "Too many evidence chunks."
            )

        if self.schema_token_reserve >= self.max_input_tokens:

            raise ValueError(
                "Schema reserve exceeds input budget."
            )


DEFAULT_LLM_SERVICE_CONFIG = LLMServiceConfig()
