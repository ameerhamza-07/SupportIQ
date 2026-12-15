
from unittest.mock import Mock

import pytest

from qdrant_client import QdrantClient

from qdrant_client.http.exceptions import (
    UnexpectedResponse,
    ResponseHandlingException
)

import backend.services.qdrant_client as service


@pytest.fixture(autouse=True)
def isolated_configuration(monkeypatch):

    service.get_qdrant_client.cache_clear()

    monkeypatch.setattr(

        service,

        "load_dotenv",

        lambda *args, **kwargs: None
    )

    monkeypatch.setenv(

        "QDRANT_URL",

        "https://example.cloud.qdrant.io"
    )

    monkeypatch.setenv(

        "QDRANT_API_KEY",

        "test-secret-key"
    )

    monkeypatch.setenv(

        "QDRANT_TIMEOUT",

        "30"
    )

    monkeypatch.setenv(

        "QDRANT_PREFER_GRPC",

        "false"
    )

    yield

    service.get_qdrant_client.cache_clear()


def test_valid_configuration():

    settings = service.load_qdrant_settings()

    assert settings.url.startswith("https://")

    assert settings.timeout == 30

    assert settings.prefer_grpc is False


@pytest.mark.parametrize(

    "variable",

    [
        "QDRANT_URL",
        "QDRANT_API_KEY"
    ]
)
def test_missing_credentials(
    monkeypatch,
    variable
):

    monkeypatch.delenv(
        variable,
        raising=False
    )

    with pytest.raises(
        service.QdrantConfigurationError
    ):

        service.load_qdrant_settings()


@pytest.mark.parametrize(

    "url",

    [
        "http://example.com",
        "not-a-url",
        "https://",
        "https://example.com/collections"
    ]
)
def test_invalid_url(monkeypatch, url):

    monkeypatch.setenv(
        "QDRANT_URL",
        url
    )

    with pytest.raises(
        service.QdrantConfigurationError
    ):

        service.load_qdrant_settings()


@pytest.mark.parametrize(

    "timeout",

    ["0", "-1", "invalid"]
)
def test_invalid_timeout(
    monkeypatch,
    timeout
):

    monkeypatch.setenv(
        "QDRANT_TIMEOUT",
        timeout
    )

    with pytest.raises(
        service.QdrantConfigurationError
    ):

        service.load_qdrant_settings()


def test_invalid_grpc_setting(monkeypatch):

    monkeypatch.setenv(
        "QDRANT_PREFER_GRPC",
        "invalid"
    )

    with pytest.raises(
        service.QdrantConfigurationError
    ):

        service.load_qdrant_settings()


def test_grpc_enabled(monkeypatch):

    monkeypatch.setenv(
        "QDRANT_PREFER_GRPC",
        "true"
    )

    settings = service.load_qdrant_settings()

    assert settings.prefer_grpc is True


def test_api_key_hidden():

    settings = service.load_qdrant_settings()

    assert "test-secret-key" not in repr(
        settings
    )


def test_client_caching(monkeypatch):

    fake_client = Mock()

    constructor = Mock(
        return_value=fake_client
    )

    monkeypatch.setattr(

        service,

        "QdrantClient",

        constructor
    )

    client_a = service.get_qdrant_client()

    client_b = service.get_qdrant_client()

    assert client_a is client_b

    constructor.assert_called_once()


def test_local_connection():

    client = QdrantClient(":memory:")

    try:

        result = service.check_qdrant_connection(
            client
        )

        assert result["connected"] is True

        assert result["collection_count"] == 0

        assert result["collections"] == []

        assert result["latency_ms"] >= 0

    finally:

        client.close()


@pytest.mark.parametrize(

    "status_code, expected_message",

    [

        (401, "authentication"),

        (403, "authentication"),

        (429, "rate limit"),

        (503, "temporarily unavailable")
    ]
)
def test_http_errors(
    status_code,
    expected_message
):

    client = Mock()

    client.get_collections.side_effect = (
        UnexpectedResponse(

            status_code=status_code,

            reason_phrase="Test error",

            content=b"",

            headers={}
        )
    )

    with pytest.raises(

        service.QdrantConnectionError,

        match=expected_message
    ):

        service.check_qdrant_connection(
            client
        )


def test_network_error():

    client = Mock()

    client.get_collections.side_effect = (
        ResponseHandlingException(
            TimeoutError("Request timed out")
        )
    )

    with pytest.raises(

        service.QdrantConnectionError,

        match="Unable to communicate"
    ):

        service.check_qdrant_connection(
            client
        )


def test_close_client(monkeypatch):

    fake_client = Mock()

    monkeypatch.setattr(

        service,

        "QdrantClient",

        Mock(return_value=fake_client)
    )

    service.get_qdrant_client()

    service.close_qdrant_client()

    fake_client.close.assert_called_once()

    assert (

        service.get_qdrant_client

        .cache_info().currsize

    ) == 0


def test_configuration_error_preserved(
    monkeypatch
):

    monkeypatch.delenv(
        "QDRANT_URL",
        raising=False
    )

    with pytest.raises(
        service.QdrantConfigurationError
    ):

        service.check_qdrant_connection()
