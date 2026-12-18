
import json
import random
import hashlib
import time

from pathlib import Path
from itertools import islice

import httpx

from qdrant_client.http.exceptions import (
    UnexpectedResponse,
    ResponseHandlingException
)


RETRYABLE_STATUS_CODES = {
    408, 429, 500, 502, 503, 504
}


def iter_batches(items, batch_size=128):

    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Invalid batch size.")

    iterator = iter(items)

    while True:

        batch = list(
            islice(iterator, batch_size)
        )

        if not batch:
            break

        yield batch


def is_retryable_error(error):

    if isinstance(error, UnexpectedResponse):

        return (
            error.status_code
            in RETRYABLE_STATUS_CODES
        )

    if isinstance(error, ResponseHandlingException):

        error = error.source

    return isinstance(
        error,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            TimeoutError,
            ConnectionError
        )
    )


def retry_operation(
    operation,
    max_attempts=5,
    base_delay=1.0,
    max_delay=30.0
):

    if type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("Invalid attempt count.")

    if base_delay < 0 or max_delay < 0:
        raise ValueError("Invalid retry delay.")

    for attempt in range(max_attempts):

        try:

            return operation()

        except Exception as error:

            if not is_retryable_error(error):
                raise

            if attempt == max_attempts - 1:
                raise

            delay = min(
                max_delay,
                base_delay * (2 ** attempt)
            )

            if isinstance(error, UnexpectedResponse):

                headers = getattr(
                    error,
                    "headers",
                    {}
                ) or {}

                retry_after = headers.get(
                    "Retry-After"
                )

                if retry_after is not None:

                    try:
                        delay = max(
                            delay,
                            float(retry_after)
                        )
                    except ValueError:
                        pass

            delay += random.uniform(0, 0.5)

            print(
                f"Temporary {type(error).__name__}. "
                f"Retrying in {delay:.2f}s."
            )

            time.sleep(delay)


def build_migration_fingerprint(identity):

    serialized = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def save_checkpoint(path, checkpoint):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(
            checkpoint,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary_path.replace(path)


def load_checkpoint(
    path,
    fingerprint,
    total_points,
    batch_size
):

    path = Path(path)

    if not path.exists():

        return {
            "fingerprint": fingerprint,
            "completed_batches": 0,
            "submitted_points": 0
        }

    checkpoint = json.loads(
        path.read_text(encoding="utf-8")
    )

    if checkpoint["fingerprint"] != fingerprint:

        raise RuntimeError(
            "Migration fingerprint mismatch."
        )

    completed = checkpoint["completed_batches"]

    submitted = checkpoint["submitted_points"]

    total_batches = (
        total_points + batch_size - 1
    ) // batch_size

    if type(completed) is not int:
        raise RuntimeError("Invalid checkpoint.")

    if not 0 <= completed <= total_batches:
        raise RuntimeError("Invalid batch position.")

    expected_submitted = min(
        completed * batch_size,
        total_points
    )

    if submitted != expected_submitted:

        raise RuntimeError(
            "Checkpoint point count mismatch."
        )

    return checkpoint
