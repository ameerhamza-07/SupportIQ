
from dataclasses import dataclass, asdict

from math import isfinite
from typing import Optional


@dataclass(frozen=True)
class GenerationConfig:
    """
    Reusable generation configuration for SupportIQ.

    Provider-specific conversion will be handled
    by the LLM client.
    """

    temperature: float = 0.2

    max_output_tokens: int = 512

    top_p: Optional[float] = None

    top_k: Optional[int] = None

    def __post_init__(self):

        if (
            isinstance(self.temperature, bool)
            or not isinstance(
                self.temperature, (int, float)
            )
            or not isfinite(self.temperature)
            or not 0.0 <= self.temperature <= 2.0
        ):

            raise ValueError(
                "Temperature must be between 0 and 2."
            )

        if (
            type(self.max_output_tokens) is not int
            or self.max_output_tokens <= 0
        ):

            raise ValueError(
                "max_output_tokens must be "
                "a positive integer."
            )

        if self.top_p is not None:

            if (
                isinstance(self.top_p, bool)
                or not isinstance(
                    self.top_p, (int, float)
                )
                or not isfinite(self.top_p)
                or not 0.0 < self.top_p <= 1.0
            ):

                raise ValueError(
                    "top_p must be greater than 0 "
                    "and at most 1."
                )

        if self.top_k is not None:

            if (
                type(self.top_k) is not int
                or self.top_k <= 0
            ):

                raise ValueError(
                    "top_k must be a positive integer."
                )

    def to_dict(self):

        return {

            key: value

            for key, value in asdict(self).items()

            if value is not None
        }


DEFAULT_GENERATION_CONFIG = GenerationConfig()
