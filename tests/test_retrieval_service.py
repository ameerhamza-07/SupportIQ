
import json

import numpy as np
import pytest

import backend.services.retrieval_service as service

from backend.services.retrieval_config import (
    RetrievalConfig
)

from backend.services.evidence import (
    format_knowledge_evidence
)

from backend.services.vector_schema import (
    KNOWLEDGE_COLLECTION
)


def make_knowledge_result(
    version="1.0.0"
):

    return {

        "rank": 1,

        "id": "test-point",

        "score": 0.8,

        "payload": {

            "document_id": "KB-REFUND-001",

            "chunk_id": "test-chunk",

            "title": "Refund Policy",

            "section": "Refund Processing Time",

            "text": (
                "Approved refunds are processed "
                "within 5-7 business days."
            ),

            "category": "REFUND",

            "document_version": version,

            "source": (
                "knowledge_base/refund_policy.md"
            )

        }

    }


def make_ticket_result():

    return {

        "rank": 1,

        "id": 10,

        "score": 0.75,

        "payload": {

            "instruction": (
                "Where is my refund?"
            ),

            "intent": "track_refund",

            "category": "REFUND",

            "source": "bitext_training"

        }

    }


@pytest.fixture
def mocked_service(monkeypatch):

    calls = {
        "embedding": 0,
        "queries": []
    }

    def fake_embedding(text):

        calls["embedding"] += 1

        vector = np.zeros(
            384,
            dtype=np.float32
        )

        vector[0] = 1.0

        return vector

    def fake_query(**kwargs):

        calls["queries"].append(kwargs)

        if (
            kwargs["collection_name"]
            == KNOWLEDGE_COLLECTION.name
        ):

            return [
                make_knowledge_result()
            ]

        return [
            make_ticket_result()
        ]

    monkeypatch.setattr(

        service,

        "generate_embedding",

        fake_embedding

    )

    monkeypatch.setattr(

        service,

        "query_vectors",

        fake_query

    )

    return calls


@pytest.mark.parametrize(

    "query",

    ["", "   ", None, 123]

)
def test_invalid_query(query):

    with pytest.raises(ValueError):

        service.retrieve_support_context(
            query
        )


def test_invalid_context_size():

    with pytest.raises(ValueError):

        RetrievalConfig(

            context_size=11,

            candidate_pool_size=10

        )


def test_ann_not_enabled():

    with pytest.raises(ValueError):

        RetrievalConfig(
            exact_search=False
        )


def test_category_filter_not_enabled():

    with pytest.raises(ValueError):

        RetrievalConfig(
            category_filtering=True
        )


def test_embedding_reused(mocked_service):

    result = service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    assert result["status"] == "ok"

    assert mocked_service["embedding"] == 1

    assert len(
        mocked_service["queries"]
    ) == 2

    first, second = (
        mocked_service["queries"]
    )

    assert first["query_vector"] is (
        second["query_vector"]
    )


def test_knowledge_version_filter(
    mocked_service
):

    service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    query = mocked_service["queries"][0]

    assert query["filters"] == {
        "document_version": "1.0.0"
    }

    assert query["exact"] is True

    assert query["top_k"] == 10


def test_skip_similar_tickets(
    mocked_service
):

    result = service.retrieve_support_context(

        "Refund status",

        include_similar_tickets=False,

        client=object()

    )

    assert result["ticket_status"] == "skipped"

    assert len(
        mocked_service["queries"]
    ) == 1


def test_ticket_filter(mocked_service):

    service.retrieve_support_context(

        "Refund status",

        ticket_filters={
            "intent": "track_refund"
        },

        client=object()

    )

    query = mocked_service["queries"][1]

    assert query["filters"] == {
        "intent": "track_refund"
    }


def test_source_references(mocked_service):

    result = service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    assert result["sources"][0][
        "citation_id"
    ] == "S1"

    assert "[S1]" in result["context"]

    assert "Refund Policy" in result["context"]

    assert result["evidence_sufficiency"] == (
        "not_evaluated"
    )


def test_tickets_not_authoritative(
    mocked_service
):

    result = service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    assert result["similar_tickets"][0][
        "authoritative_evidence"
    ] is False


def test_duplicate_evidence_removed():

    item = make_knowledge_result()

    evidence = format_knowledge_evidence(

        [item, item],

        active_version="1.0.0"

    )

    assert len(evidence) == 1


def test_wrong_version_rejected():

    with pytest.raises(ValueError):

        format_knowledge_evidence(

            [
                make_knowledge_result(
                    version="2.0.0"
                )
            ],

            active_version="1.0.0"

        )


def test_missing_payload_rejected():

    item = make_knowledge_result()

    del item["payload"]["text"]

    with pytest.raises(ValueError):

        format_knowledge_evidence(

            [item],

            active_version="1.0.0"

        )


def test_empty_knowledge(
    monkeypatch,
    mocked_service
):

    monkeypatch.setattr(

        service,

        "query_vectors",

        lambda **kwargs: []

    )

    result = service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    assert result["status"] == "no_evidence"

    assert result["requires_human_review"]

    assert "no_policy_evidence" in (
        result["review_reasons"]
    )


def test_embedding_failure(
    monkeypatch
):

    def fail(text):

        raise RuntimeError(
            "Embedding unavailable"
        )

    monkeypatch.setattr(

        service,

        "generate_embedding",

        fail

    )

    result = service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    assert result["status"] == "unavailable"

    assert result["requires_human_review"]

    assert "embedding_service_error" in (
        result["review_reasons"]
    )


def test_knowledge_failure(
    monkeypatch,
    mocked_service
):

    def fake_query(**kwargs):

        if (
            kwargs["collection_name"]
            == KNOWLEDGE_COLLECTION.name
        ):

            raise RuntimeError(
                "Knowledge unavailable"
            )

        return [
            make_ticket_result()
        ]

    monkeypatch.setattr(

        service,

        "query_vectors",

        fake_query

    )

    result = service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    assert result["status"] == "partial"

    assert result["requires_human_review"]

    assert result["knowledge_status"] == (
        "unavailable"
    )

    assert len(
        result["similar_tickets"]
    ) == 1


def test_ticket_failure(
    monkeypatch,
    mocked_service
):

    def fake_query(**kwargs):

        if (
            kwargs["collection_name"]
            == KNOWLEDGE_COLLECTION.name
        ):

            return [
                make_knowledge_result()
            ]

        raise RuntimeError(
            "Tickets unavailable"
        )

    monkeypatch.setattr(

        service,

        "query_vectors",

        fake_query

    )

    result = service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    assert result["status"] == "partial"

    assert result["knowledge_status"] == (
        "retrieved"
    )

    assert result["ticket_status"] == (
        "unavailable"
    )

    assert len(result["evidence"]) == 1


def test_json_serialization(mocked_service):

    result = service.retrieve_support_context(

        "Refund status",

        client=object()

    )

    serialized = json.dumps(

        result,

        allow_nan=False

    )

    assert isinstance(
        serialized,
        str
    )
