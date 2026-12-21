
import re

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator
)


class SupportResponse(BaseModel):
    """
    Structured LLM-generated customer support draft.

    This schema validates structure and consistency,
    not factual correctness or final authorization.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True
    )

    answer: str = Field(
        min_length=1,
        max_length=2000,
        description=(
            "Concise customer-facing response "
            "grounded in supplied policy evidence."
        )
    )

    citations: list[str] = Field(
        max_length=10,
        description=(
            "Unique citation IDs from supplied evidence, "
            "such as S1 and S2."
        )
    )

    evidence_sufficient: bool = Field(
        description=(
            "Whether the supplied evidence is sufficient "
            "to answer the customer's question."
        )
    )

    requires_human_review: bool = Field(
        description=(
            "Whether the draft requires human review."
        )
    )

    escalation_reason: str | None = Field(
        max_length=500,
        description=(
            "Reason for human review, or null "
            "when review is not requested."
        )
    )

    @field_validator("citations")
    @classmethod
    def validate_citations(cls, citations):

        for citation in citations:

            if not re.fullmatch(
                r"S[1-9]\d*",
                citation
            ):

                raise ValueError(
                    "Invalid citation ID."
                )

        if len(citations) != len(set(citations)):

            raise ValueError(
                "Duplicate citations are not allowed."
            )

        return citations

    @model_validator(mode="after")
    def validate_response_consistency(self):

        if self.evidence_sufficient:

            if not self.citations:

                raise ValueError(
                    "Sufficient evidence requires citations."
                )

        if not self.evidence_sufficient:

            if not self.requires_human_review:

                raise ValueError(
                    "Insufficient evidence requires "
                    "human review."
                )

        if self.requires_human_review:

            if not self.escalation_reason:

                raise ValueError(
                    "Human review requires an "
                    "escalation reason."
                )

        elif self.escalation_reason is not None:

            raise ValueError(
                "Escalation reason must be null "
                "when human review is not requested."
            )

        return self
