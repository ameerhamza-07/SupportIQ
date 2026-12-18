
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalConfig:

    mode: str = "dense"

    context_size: int = 3

    candidate_pool_size: int = 10

    similar_ticket_count: int = 5

    document_version: str = "1.0.0"

    exact_search: bool = True

    category_filtering: bool = False

    max_attempts: int = 2

    base_retry_delay: float = 0.5

    max_retry_delay: float = 2.0

    max_query_characters: int = 10000

    def __post_init__(self):

        if self.mode != "dense":
            raise ValueError(
                "Only evaluated dense mode is enabled."
            )

        for name in (
            "context_size",
            "candidate_pool_size",
            "similar_ticket_count",
            "max_attempts",
            "max_query_characters"
        ):

            value = getattr(self, name)

            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if self.context_size > self.candidate_pool_size:
            raise ValueError(
                "Context size cannot exceed candidate pool."
            )

        if not self.document_version.strip():
            raise ValueError(
                "Document version cannot be empty."
            )

        if not self.exact_search:
            raise ValueError(
                "ANN has not been approved."
            )

        if self.category_filtering:
            raise ValueError(
                "Predicted category filtering is disabled."
            )

        if not (
            0 <= self.base_retry_delay
            <= self.max_retry_delay
        ):
            raise ValueError(
                "Invalid retry delays."
            )


DEFAULT_RETRIEVAL_CONFIG = RetrievalConfig()
