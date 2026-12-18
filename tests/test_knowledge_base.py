
import json
import hashlib

import numpy as np
import pytest

from backend.services.knowledge_loader import (
    parse_markdown_sections,
    load_knowledge_documents
)

from backend.services.document_chunking import (
    get_tokenizer,
    count_tokens,
    split_section,
    build_document_chunks
)

from backend.services.vector_points import (
    build_knowledge_point,
    iter_knowledge_points
)


@pytest.fixture(scope="module")
def tokenizer():

    return get_tokenizer()


@pytest.fixture
def document():

    return {

        "document_id": "KB-TEST-001",

        "title": "Test Refund Policy",

        "category": "REFUND",

        "document_version": "1.0.0",

        "source": "knowledge_base/test.md",

        "intents": ["get_refund"],

        "sections": [

            {
                "heading": "Refund Time",
                "text": (
                    "Approved refunds are processed "
                    "within seven business days."
                )
            }
        ]
    }


def test_parse_document():

    title, sections = parse_markdown_sections(

        "# Refund Policy\n\n"

        "## Eligibility\n\n"

        "Returns are allowed within seven days."
    )

    assert title == "Refund Policy"

    assert len(sections) == 1

    assert sections[0]["heading"] == "Eligibility"


@pytest.mark.parametrize(

    "text",

    [
        "",
        "# Title",
        "# Title\n## Empty Section",
        "# Title\nText outside section"
    ]
)
def test_invalid_document(text):

    with pytest.raises(ValueError):

        parse_markdown_sections(text)


def test_duplicate_sections():

    with pytest.raises(ValueError):

        parse_markdown_sections(

            "# Title\n"

            "## Same\nFirst text.\n"

            "## Same\nSecond text."
        )


def test_load_documents():

    documents = load_knowledge_documents()

    assert len(documents) == 11

    assert len({

        document["document_id"]

        for document in documents

    }) == 11


def test_fingerprint_mismatch(tmp_path):

    path = tmp_path / "policy.md"

    path.write_text(

        "# Policy\n## Section\nOriginal text.",

        encoding="utf-8"
    )

    manifest = {

        "document_count": 1,

        "documents": [

            {
                "document_id": "KB-TEST-001",
                "filename": "policy.md",
                "title": "Policy",
                "sections": 1,
                "sha256": hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            }
        ]
    }

    (tmp_path / "manifest.json").write_text(

        json.dumps(manifest),

        encoding="utf-8"
    )

    path.write_text(

        "# Policy\n## Section\nModified text.",

        encoding="utf-8"
    )

    with pytest.raises(ValueError):

        load_knowledge_documents(tmp_path)


def test_short_section(tokenizer):

    text = "Refunds take seven business days."

    assert split_section(

        text,

        tokenizer

    ) == [text]


def test_empty_section(tokenizer):

    assert split_section(

        "   ",

        tokenizer

    ) == []


def test_long_section(tokenizer):

    text = "Refund requests require verification. " * 100

    chunks = split_section(

        text,

        tokenizer,

        max_tokens=40,

        overlap=5
    )

    assert len(chunks) > 1

    assert all(

        count_tokens(chunk, tokenizer) <= 40

        for chunk in chunks
    )


def test_long_sentence(tokenizer):

    text = " ".join(

        f"refund item {i}"

        for i in range(200)
    )

    chunks = split_section(

        text,

        tokenizer,

        max_tokens=40,

        overlap=5
    )

    assert len(chunks) > 1

    assert all(

        count_tokens(chunk, tokenizer) <= 40

        for chunk in chunks
    )


def test_invalid_overlap(tokenizer):

    with pytest.raises(ValueError):

        split_section(

            "Refund policy.",

            tokenizer,

            max_tokens=20,

            overlap=20
        )


def test_document_chunks(document, tokenizer):

    chunks = build_document_chunks(

        document,

        tokenizer=tokenizer
    )

    assert len(chunks) == 1

    assert chunks[0]["category"] == "REFUND"

    assert chunks[0]["token_count"] <= 256

    assert "Refund Time" in chunks[0]["embedding_text"]


def test_deterministic_ids(document, tokenizer):

    first = build_document_chunks(

        document,

        tokenizer=tokenizer
    )

    second = build_document_chunks(

        document,

        tokenizer=tokenizer
    )

    assert first == second


def test_version_changes_id(document, tokenizer):

    first = build_document_chunks(

        document,

        tokenizer=tokenizer
    )

    document["document_version"] = "2.0.0"

    second = build_document_chunks(

        document,

        tokenizer=tokenizer
    )

    assert first[0]["point_id"] != second[0]["point_id"]


def test_content_changes_id(document, tokenizer):

    first = build_document_chunks(

        document,

        tokenizer=tokenizer
    )

    document["sections"][0]["text"] = (

        "Approved refunds take five business days."
    )

    second = build_document_chunks(

        document,

        tokenizer=tokenizer
    )

    assert first[0]["point_id"] != second[0]["point_id"]


def test_knowledge_point(document, tokenizer):

    chunk = build_document_chunks(

        document,

        tokenizer=tokenizer

    )[0]

    vector = np.zeros(384, dtype=np.float32)

    vector[0] = 1.0

    point = build_knowledge_point(

        vector,

        chunk
    )

    assert point["id"] == chunk["point_id"]

    assert len(point["vector"]) == 384

    assert point["payload"]["category"] == "REFUND"


def test_invalid_vector_dimension(
    document,
    tokenizer
):

    chunk = build_document_chunks(

        document,

        tokenizer=tokenizer

    )[0]

    with pytest.raises(ValueError):

        build_knowledge_point(

            np.ones(100),

            chunk
        )


def test_invalid_vector_norm(
    document,
    tokenizer
):

    chunk = build_document_chunks(

        document,

        tokenizer=tokenizer

    )[0]

    with pytest.raises(ValueError):

        build_knowledge_point(

            np.zeros(384),

            chunk
        )


def test_misaligned_knowledge_points():

    with pytest.raises(ValueError):

        list(

            iter_knowledge_points(

                np.zeros((2, 384)),

                []
            )
        )
