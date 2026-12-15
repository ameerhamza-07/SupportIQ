
import os

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from urllib.parse import urlparse

from dotenv import load_dotenv

from qdrant_client import QdrantClient

from qdrant_client.http.exceptions import (
    UnexpectedResponse,
    ResponseHandlingException
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


class QdrantConfigurationError(ValueError):
    """Invalid Qdrant configuration."""


class QdrantConnectionError(RuntimeError):
    """Qdrant connection or request failure."""


@dataclass(frozen=True)
class QdrantSettings:

    url: str

    api_key: str = field(repr=False)

    timeout: int = 30

    prefer_grpc: bool = False


def load_qdrant_settings():

    load_dotenv(
        PROJECT_ROOT / ".env",
        override=False
    )

    url = os.getenv(
        "QDRANT_URL", ""
    ).strip()

    api_key = os.getenv(
        "QDRANT_API_KEY", ""
    ).strip()

    timeout_value = os.getenv(
        "QDRANT_TIMEOUT", "30"
    ).strip()

    grpc_value = os.getenv(
        "QDRANT_PREFER_GRPC", "false"
    ).strip().lower()

    if not url:

        raise QdrantConfigurationError(
            "QDRANT_URL is missing."
        )

    if not api_key:

        raise QdrantConfigurationError(
            "QDRANT_API_KEY is missing."
        )

    parsed_url = urlparse(url)

    if (
        parsed_url.scheme != "https"
        or not parsed_url.hostname
        or parsed_url.username
        or parsed_url.password
        or parsed_url.query
        or parsed_url.fragment
        or parsed_url.path not in ("", "/")
    ):

        raise QdrantConfigurationError(
            "QDRANT_URL must be a valid HTTPS "
            "cluster endpoint."
        )

    try:

        timeout = int(timeout_value)

    except ValueError:

        raise QdrantConfigurationError(
            "QDRANT_TIMEOUT must be an integer."
        ) from None

    if timeout <= 0:

        raise QdrantConfigurationError(
            "QDRANT_TIMEOUT must be positive."
        )

    if grpc_value not in ("true", "false"):

        raise QdrantConfigurationError(
            "QDRANT_PREFER_GRPC must be "
            "true or false."
        )

    return QdrantSettings(

        url=url,

        api_key=api_key,

        timeout=timeout,

        prefer_grpc=(
            grpc_value == "true"
        )
    )


@lru_cache(maxsize=1)
def get_qdrant_client():

    settings = load_qdrant_settings()

    return QdrantClient(

        url=settings.url,

        api_key=settings.api_key,

        timeout=settings.timeout,

        prefer_grpc=settings.prefer_grpc
    )


def check_qdrant_connection(client=None):

    start_time = perf_counter()

    try:

        if client is None:

            client = get_qdrant_client()

        response = client.get_collections()

    except UnexpectedResponse as error:

        status_code = error.status_code

        if status_code in (401, 403):

            message = (
                "Qdrant authentication failed. "
                "Check API key, permissions "
                "and expiration."
            )

        elif status_code == 429:

            message = (
                "Qdrant request rate limit exceeded."
            )

        elif status_code >= 500:

            message = (
                "Qdrant server is temporarily "
                "unavailable."
            )

        else:

            message = (
                f"Qdrant returned HTTP {status_code}."
            )

        raise QdrantConnectionError(
            message
        ) from None

    except ResponseHandlingException:

        raise QdrantConnectionError(
            "Unable to communicate with Qdrant. "
            "Check internet connection, endpoint "
            "and timeout."
        ) from None

    except QdrantConfigurationError:

        raise

    except Exception:

        raise QdrantConnectionError(
            "Unexpected Qdrant connection failure."
        ) from None

    collection_names = sorted(

        collection.name

        for collection in response.collections
    )

    latency_ms = (
        perf_counter() - start_time
    ) * 1000

    return {

        "connected": True,

        "collection_count": len(
            collection_names
        ),

        "collections": collection_names,

        "latency_ms": round(
            latency_ms,
            4
        )
    }


def close_qdrant_client():

    if get_qdrant_client.cache_info().currsize:

        client = get_qdrant_client()

        try:

            client.close()

        finally:

            get_qdrant_client.cache_clear()
