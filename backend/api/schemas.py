"""Public HTTP contracts for SupportIQ."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

MAX_QUERY_LENGTH = 10_000


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class TicketRequest(APIModel):
    query: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=1,
            max_length=MAX_QUERY_LENGTH,
            strict=True,
        ),
    ]


class RootResponse(APIModel):
    service: Literal["SupportIQ"] = "SupportIQ"
    docs: Literal["/docs"] = "/docs"


class HealthResponse(APIModel):
    status: Literal["ok"] = "ok"
    check: Literal["liveness"] = "liveness"


class ServiceInfoResponse(APIModel):
    service: Literal["SupportIQ"] = "SupportIQ"
    api_version: Literal["v1"] = "v1"
    review_mode: Literal["manual_only"] = "manual_only"
    automatic_response_allowed: Literal[False] = False


class InvalidRequestResponse(APIModel):
    detail: Literal["Invalid request."] = "Invalid request."
