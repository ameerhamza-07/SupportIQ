
import os

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from pydantic import BaseModel, ValidationError

from google import genai
from google.genai import types, errors

from backend.services.llm_config import (
    GenerationConfig,
    DEFAULT_GENERATION_CONFIG
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class LLMConfigurationError(RuntimeError):
    """Invalid LLM configuration."""


class LLMRequestError(RuntimeError):
    """LLM provider request failed."""

    def __init__(
        self,
        message,
        status_code=None,
        retryable=False
    ):

        super().__init__(message)

        self.status_code = status_code
        self.retryable = retryable


class LLMResponseError(RuntimeError):
    """LLM returned an unusable response."""


@dataclass(frozen=True)
class GeminiSettings:

    api_key: str = field(repr=False)

    model: str

    timeout_ms: int = 30000


def load_gemini_settings():

    load_dotenv(
        PROJECT_ROOT / ".env",
        override=False
    )

    api_key = os.getenv(
        "GEMINI_API_KEY", ""
    ).strip()

    model = os.getenv(
        "GEMINI_MODEL", ""
    ).strip().removeprefix("models/")

    if not api_key or api_key == "your_actual_api_key_here":

        raise LLMConfigurationError(
            "GEMINI_API_KEY is missing or invalid."
        )

    if not model:

        raise LLMConfigurationError(
            "GEMINI_MODEL is missing."
        )

    try:

        timeout_ms = int(
            os.getenv(
                "GEMINI_TIMEOUT_MS", "30000"
            )
        )

    except ValueError:

        raise LLMConfigurationError(
            "GEMINI_TIMEOUT_MS must be an integer."
        ) from None

    if timeout_ms <= 0:

        raise LLMConfigurationError(
            "GEMINI_TIMEOUT_MS must be positive."
        )

    return GeminiSettings(
        api_key=api_key,
        model=model,
        timeout_ms=timeout_ms
    )


@lru_cache(maxsize=1)
def get_gemini_client():

    settings = load_gemini_settings()

    return genai.Client(
        api_key=settings.api_key,
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=settings.timeout_ms,
            retry_options=types.HttpRetryOptions(
                attempts=1
            )
        )
    )


def close_gemini_client():

    if get_gemini_client.cache_info().currsize:

        try:

            get_gemini_client().close()

        finally:

            get_gemini_client.cache_clear()


def extract_token_usage(response):

    usage = getattr(
        response,
        "usage_metadata",
        None
    )

    return {
        "input_tokens": getattr(
            usage,
            "prompt_token_count",
            None
        ),
        "output_tokens": getattr(
            usage,
            "candidates_token_count",
            None
        ),
        "thinking_tokens": getattr(
            usage,
            "thoughts_token_count",
            None
        ),
        "total_tokens": getattr(
            usage,
            "total_token_count",
            None
        )
    }


def extract_finish_reason(response):

    candidates = getattr(
        response,
        "candidates",
        None
    )

    if not candidates:

        return "NO_CANDIDATES"

    reason = getattr(
        candidates[0],
        "finish_reason",
        None
    )

    if reason is None:

        return "UNKNOWN"

    return str(
        getattr(reason, "value", reason)
    )


def build_gemini_schema(
    response_schema: type[BaseModel]
):
    """
    Build a Gemini-compatible schema without
    weakening local Pydantic validation.
    """

    if (
        not isinstance(response_schema, type)
        or not issubclass(
            response_schema,
            BaseModel
        )
    ):

        raise TypeError(
            "response_schema must be a "
            "Pydantic model class."
        )

    schema = response_schema.model_json_schema()

    unsupported_fields = {
        "additionalProperties"
    }

    def clean_schema(node):

        if isinstance(node, dict):

            return {
                key: clean_schema(value)

                for key, value in node.items()

                if key not in unsupported_fields
            }

        if isinstance(node, list):

            return [
                clean_schema(item)
                for item in node
            ]

        return node

    return clean_schema(schema)


def generate_text(
    prompt: str,
    system_instruction: str | None = None,
    generation_config: GenerationConfig = (
        DEFAULT_GENERATION_CONFIG
    ),
    client=None,
    model: str | None = None,
    response_schema: type[BaseModel] | None = None
):

    if not isinstance(prompt, str) or not prompt.strip():

        raise ValueError(
            "Prompt must be a non-empty string."
        )

    if system_instruction is not None:

        if (
            not isinstance(system_instruction, str)
            or not system_instruction.strip()
        ):

            raise ValueError(
                "System instruction must be non-empty."
            )

    if not isinstance(
        generation_config,
        GenerationConfig
    ):

        raise TypeError(
            "Invalid generation configuration."
        )

    if model is None:

        model = load_gemini_settings().model

    if client is None:

        client = get_gemini_client()

    config_data = generation_config.to_dict()

    config_data["candidate_count"] = 1

    if system_instruction is not None:

        config_data["system_instruction"] = (
            system_instruction
        )

    # Structured generation configuration.
    # Remove unsupported provider schema properties.

    if response_schema is not None:

        config_data["response_mime_type"] = (
            "application/json"
        )

        config_data["response_schema"] = (
            build_gemini_schema(response_schema)
        )

    config = types.GenerateContentConfig(
        **config_data
    )

    start = perf_counter()

    try:

        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config
        )

    except errors.APIError as exc:

        status_code = getattr(exc, "code", None)

        retryable = status_code in {
            408, 429, 500, 502, 503, 504
        }

        raise LLMRequestError(
            f"Gemini API request failed "
            f"(status={status_code}).",
            status_code=status_code,
            retryable=retryable
        ) from None

    except Exception:

        raise LLMRequestError(
            "Gemini request failed before a "
            "usable response was received."
        ) from None

    latency_ms = (
        perf_counter() - start
    ) * 1000

    finish_reason = extract_finish_reason(response)

    if finish_reason != "STOP":

        raise LLMResponseError(
            f"Incomplete or blocked generation: "
            f"{finish_reason}"
        )

    text = getattr(response, "text", None)

    if not isinstance(text, str) or not text.strip():

        raise LLMResponseError(
            "Gemini returned no usable text."
        )

    return {
        "status": "ok",
        "provider": "gemini",
        "model": model,
        "text": text.strip(),
        "finish_reason": finish_reason,
        "usage": extract_token_usage(response),
        "latency_ms": round(latency_ms, 4)
    }


def generate_structured(
    prompt: str,
    response_schema: type[BaseModel],
    system_instruction: str | None = None,
    generation_config: GenerationConfig = (
        DEFAULT_GENERATION_CONFIG
    ),
    client=None,
    model: str | None = None
):

    if (
        not isinstance(response_schema, type)
        or not issubclass(
            response_schema,
            BaseModel
        )
    ):

        raise TypeError(
            "A Pydantic response schema is required."
        )

    result = generate_text(
        prompt=prompt,
        system_instruction=system_instruction,
        generation_config=generation_config,
        client=client,
        model=model,
        response_schema=response_schema
    )

    # Apply the original strict Pydantic schema.

    try:

        parsed_response = (
            response_schema.model_validate_json(
                result["text"]
            )
        )

    except ValidationError:

        raise LLMResponseError(
            "Generated response failed "
            "structured output validation."
        ) from None

    metadata = {
        key: value

        for key, value in result.items()

        if key != "text"
    }

    return {
        **metadata,
        "response": parsed_response.model_dump(
            mode="json"
        )
    }
