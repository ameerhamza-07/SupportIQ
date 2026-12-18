
from math import isfinite


REQUIRED_EVIDENCE_FIELDS = (
    "document_id",
    "chunk_id",
    "title",
    "section",
    "text",
    "category",
    "document_version",
    "source"
)


def format_knowledge_evidence(
    results,
    active_version
):

    evidence = []

    seen_chunks = set()

    for result in results:

        payload = result["payload"]

        for field in REQUIRED_EVIDENCE_FIELDS:

            value = payload.get(field)

            if (
                not isinstance(value, str)
                or not value.strip()
            ):
                raise ValueError(
                    f"Invalid evidence field: {field}"
                )

        if (
            payload["document_version"]
            != active_version
        ):
            raise ValueError(
                "Unexpected document version."
            )

        chunk_id = payload["chunk_id"]

        if chunk_id in seen_chunks:
            continue

        score = float(result["score"])

        if not isfinite(score):
            raise ValueError(
                "Invalid similarity score."
            )

        seen_chunks.add(chunk_id)

        evidence.append({

            "citation_id": f"S{len(evidence) + 1}",

            "rank": len(evidence) + 1,

            "point_id": str(result["id"]),

            "document_id": payload["document_id"],

            "chunk_id": chunk_id,

            "title": payload["title"],

            "section": payload["section"],

            "text": payload["text"],

            "category": payload["category"],

            "document_version": (
                payload["document_version"]
            ),

            "source": payload["source"],

            "similarity": round(score, 6)

        })

    return evidence


def build_evidence_context(evidence):

    blocks = []

    for item in evidence:

        block = (
            f"[{item['citation_id']}]\n"
            f"Document: {item['title']}\n"
            f"Section: {item['section']}\n"
            f"Version: {item['document_version']}\n"
            f"Source: {item['source']}\n"
            f"Content: {item['text']}"
        )

        blocks.append(block)

    return "\n\n".join(blocks)


def build_source_references(evidence):

    return [

        {
            "citation_id": item["citation_id"],
            "document_id": item["document_id"],
            "chunk_id": item["chunk_id"],
            "title": item["title"],
            "section": item["section"],
            "source": item["source"],
            "document_version": (
                item["document_version"]
            )
        }

        for item in evidence

    ]
