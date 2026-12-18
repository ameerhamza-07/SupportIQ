
import pytest
import httpx

from unittest.mock import Mock

from backend.services.vector_ingestion import (
    iter_batches,
    is_retryable_error,
    retry_operation,
    build_migration_fingerprint,
    save_checkpoint,
    load_checkpoint
)


def test_batch_generation():

    batches = list(
        iter_batches(range(10), 4)
    )

    assert batches == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9]
    ]


def test_empty_batch():

    assert list(
        iter_batches([], 128)
    ) == []


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, True, 1.5]
)
def test_invalid_batch_size(batch_size):

    with pytest.raises(ValueError):

        list(
            iter_batches(
                range(10),
                batch_size
            )
        )


def test_retryable_timeout():

    assert is_retryable_error(
        httpx.ReadTimeout("Timeout")
    )


def test_non_retryable_error():

    assert not is_retryable_error(
        ValueError("Invalid vector")
    )


def test_successful_retry(monkeypatch):

    monkeypatch.setattr(
        "backend.services.vector_ingestion.time.sleep",
        lambda seconds: None
    )

    operation = Mock(
        side_effect=[
            httpx.ReadTimeout("Timeout"),
            "success"
        ]
    )

    assert retry_operation(operation) == "success"

    assert operation.call_count == 2


def test_permanent_error():

    operation = Mock(
        side_effect=ValueError("Invalid input")
    )

    with pytest.raises(ValueError):

        retry_operation(operation)

    assert operation.call_count == 1


def test_retry_exhaustion(monkeypatch):

    monkeypatch.setattr(
        "backend.services.vector_ingestion.time.sleep",
        lambda seconds: None
    )

    operation = Mock(
        side_effect=httpx.ReadTimeout("Timeout")
    )

    with pytest.raises(httpx.ReadTimeout):

        retry_operation(
            operation,
            max_attempts=3
        )

    assert operation.call_count == 3


def test_fingerprint_deterministic():

    first = build_migration_fingerprint({
        "a": 1,
        "b": 2
    })

    second = build_migration_fingerprint({
        "b": 2,
        "a": 1
    })

    assert first == second

    assert len(first) == 64


def test_fingerprint_changes():

    assert build_migration_fingerprint(
        {"batch_size": 128}
    ) != build_migration_fingerprint(
        {"batch_size": 256}
    )


def test_missing_checkpoint(tmp_path):

    result = load_checkpoint(
        tmp_path / "checkpoint.json",
        "fingerprint",
        100,
        20
    )

    assert result["completed_batches"] == 0

    assert result["submitted_points"] == 0


def test_checkpoint_roundtrip(tmp_path):

    path = tmp_path / "checkpoint.json"

    checkpoint = {
        "fingerprint": "abc",
        "completed_batches": 2,
        "submitted_points": 40
    }

    save_checkpoint(path, checkpoint)

    assert load_checkpoint(
        path,
        "abc",
        100,
        20
    ) == checkpoint


def test_checkpoint_mismatch(tmp_path):

    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, {
        "fingerprint": "old",
        "completed_batches": 1,
        "submitted_points": 20
    })

    with pytest.raises(RuntimeError):

        load_checkpoint(
            path,
            "new",
            100,
            20
        )


def test_invalid_checkpoint_count(tmp_path):

    path = tmp_path / "checkpoint.json"

    save_checkpoint(path, {
        "fingerprint": "abc",
        "completed_batches": 2,
        "submitted_points": 99
    })

    with pytest.raises(RuntimeError):

        load_checkpoint(
            path,
            "abc",
            100,
            20
        )


def test_final_partial_batch(tmp_path):

    path = tmp_path / "checkpoint.json"

    checkpoint = {
        "fingerprint": "abc",
        "completed_batches": 3,
        "submitted_points": 45
    }

    save_checkpoint(path, checkpoint)

    assert load_checkpoint(
        path,
        "abc",
        45,
        20
    ) == checkpoint
