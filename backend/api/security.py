"""Local API access control and bounded, process-local admission."""
import os
import re
import secrets
from collections import deque
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated
from urllib.parse import urlsplit

from dotenv import dotenv_values
from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173",
                   "http://localhost:3000", "http://127.0.0.1:3000")
KEY_PATTERN = re.compile(r"[A-Za-z0-9_-]{32,128}")
header = APIKeyHeader(name="X-API-Key", scheme_name="SupportIQKey", auto_error=False)


@dataclass(frozen=True)
class APISettings:
    agent_key: str = field(default="", repr=False)
    customer_key: str = field(default="", repr=False)
    allowed_origins: tuple[str, ...] = DEFAULT_ORIGINS
    requests_per_minute: int = 10
    max_concurrent: int = 1
    max_body_bytes: int = 128 * 1024
    body_timeout_seconds: int = 10

    def __post_init__(self):
        for value in (self.requests_per_minute, self.max_concurrent,
                      self.max_body_bytes, self.body_timeout_seconds):
            if type(value) is not int or value <= 0:
                raise ValueError("API limits must be positive integers.")
        for origin in self.allowed_origins:
            parsed = urlsplit(origin)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                    or parsed.username or parsed.password or parsed.path
                    or parsed.query or parsed.fragment or "*" in origin
                    or any(ch.isspace() for ch in origin)):
                raise ValueError("CORS origins must be explicit HTTP(S) origins.")
            # Validate port syntax/range as well.
            _ = parsed.port

    @property
    def configured(self):
        return (
            isinstance(self.agent_key, str) and isinstance(self.customer_key, str)
            and KEY_PATTERN.fullmatch(self.agent_key) is not None
            and KEY_PATTERN.fullmatch(self.customer_key) is not None
            and not secrets.compare_digest(self.agent_key, self.customer_key)
        )


def load_api_settings() -> APISettings:
    values = dotenv_values(ROOT / ".env", interpolate=False)
    def get(name, default=""):
        return os.environ.get(name, values.get(name) or default)
    origins = tuple(x.strip() for x in get(
        "SUPPORTIQ_CORS_ORIGINS", ",".join(DEFAULT_ORIGINS)
    ).split(",") if x.strip())
    return APISettings(
        agent_key=get("SUPPORTIQ_AGENT_API_KEY"),
        customer_key=get("SUPPORTIQ_CUSTOMER_API_KEY"),
        allowed_origins=origins,
    )


def authenticate(key, settings: APISettings) -> str:
    if not settings.configured:
        raise HTTPException(503, "API authentication is not configured.")
    # Compare both valid-length values against both keys; never log a key.
    if not isinstance(key, str) or KEY_PATTERN.fullmatch(key) is None:
        raise HTTPException(401, "Authentication required.",
                            headers={"WWW-Authenticate": "APIKey"})
    is_agent = secrets.compare_digest(key, settings.agent_key)
    is_customer = secrets.compare_digest(key, settings.customer_key)
    if is_agent:
        return "agent"
    if is_customer:
        return "customer"
    raise HTTPException(401, "Authentication required.",
                        headers={"WWW-Authenticate": "APIKey"})


class AdmissionController:
    """Sliding 60-second window per authenticated role; global in-flight cap."""
    def __init__(self, settings: APISettings, clock=monotonic):
        self.settings = settings
        self.clock = clock
        self.lock = Lock()
        self.history = {"agent": deque(), "customer": deque()}
        self.active = 0

    def acquire(self, role):
        with self.lock:
            now = self.clock()
            history = self.history[role]
            while history and now - history[0] >= 60:
                history.popleft()
            if len(history) >= self.settings.requests_per_minute:
                retry = max(1, ceil(60 - (now - history[0])))
                raise HTTPException(429, "Rate limit exceeded.",
                                    headers={"Retry-After": str(retry)})
            if self.active >= self.settings.max_concurrent:
                raise HTTPException(503, "Support service busy.",
                                    headers={"Retry-After": "1"})
            history.append(now)
            self.active += 1

    def release(self):
        with self.lock:
            self.active -= 1


def authorize(request: Request, key, allowed_roles):
    # Reject repeated headers rather than accepting an ambiguous credential.
    if len(request.headers.getlist("x-api-key")) != 1:
        key = None
    role = authenticate(key, request.app.state.api_settings)
    if role not in allowed_roles:
        raise HTTPException(403, "Access denied.")
    return role


async def require_agent(
    request: Request, key: Annotated[str | None, Security(header)]
):
    role = authorize(request, key, {"agent"})
    controller = request.app.state.admission
    controller.acquire(role)
    try:
        yield role
    finally:
        controller.release()


async def require_support_access(
    request: Request, key: Annotated[str | None, Security(header)]
):
    role = authorize(request, key, {"agent", "customer"})
    controller = request.app.state.admission
    controller.acquire(role)
    try:
        yield role
    finally:
        controller.release()
