
import json

from time import perf_counter

from backend.services.knowledge_loader import (
    load_knowledge_documents
)

from backend.services.document_chunking import (
    build_knowledge_chunks
)

from backend.services.embeddings import (
    generate_embeddings
)

from backend.services.vector_points import (
    iter_knowledge_points
)

from backend.services.vector_schema import (
    KNOWLEDGE_COLLECTION
)

from backend.services.vector_collections import (
    ensure_collection
)

from backend.services.qdrant_client import (
    get_qdrant_client,
    close_qdrant_client
)

from backend.services.vector_store import (
    upsert_points,
    count_points
)

from backend.services.vector_ingestion import (
    iter_batches,
    retry_operation
)


BATCH_SIZE = 32


def get_remote_ids(client):

    ids = set()

    offset = None

    while True:

        records, next_offset = retry_operation(
            lambda: client.scroll(
                collection_name=KNOWLEDGE_COLLECTION.name,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False
            )
        )

        ids.update(
            str(record.id)
            for record in records
        )

        if next_offset is None:
            break

        offset = next_offset

    return ids


def ingest_knowledge_base():

    documents = load_knowledge_documents()

    chunks = build_knowledge_chunks(
        documents
    )

    expected_ids = {
        chunk["point_id"]
        for chunk in chunks
    }

    client = get_qdrant_client()

    ensure_collection(
        schema=KNOWLEDGE_COLLECTION,
        client=client
    )

    existing_ids = get_remote_ids(client)

    unexpected_ids = (
        existing_ids - expected_ids
    )

    if unexpected_ids:

        raise RuntimeError(
            "Unexpected knowledge points exist. "
            "Review document versions before ingestion."
        )

    start_time = perf_counter()

    embeddings = generate_embeddings(

        [
            chunk["embedding_text"]
            for chunk in chunks
        ],

        batch_size=BATCH_SIZE,

        show_progress=True
    )

    points = iter_knowledge_points(
        embeddings,
        chunks
    )

    submitted = 0

    for batch in iter_batches(
        points,
        BATCH_SIZE
    ):

        result = retry_operation(

            lambda: upsert_points(

                collection_name=(
                    KNOWLEDGE_COLLECTION.name
                ),

                points=batch,

                client=client
            )
        )

        if result["status"] != "completed":

            raise RuntimeError(
                "Knowledge batch was not completed."
            )

        submitted += len(batch)

        print(
            f"Uploaded {submitted}/{len(chunks)}",
            flush=True
        )

    final_ids = get_remote_ids(client)

    if final_ids != expected_ids:

        raise RuntimeError(
            "Knowledge point ID mismatch."
        )

    final_count = count_points(
        KNOWLEDGE_COLLECTION.name,
        client=client
    )

    if final_count != len(chunks):

        raise RuntimeError(
            "Knowledge point count mismatch."
        )

    report = {

        "documents": len(documents),

        "chunks": len(chunks),

        "initial_points": len(existing_ids),

        "submitted_points": submitted,

        "final_points": final_count,

        "duration_seconds": (
            perf_counter() - start_time
        ),

        "status": "ingested_pending_integrity_check"
    }

    print(
        json.dumps(report, indent=4)
    )

    return report


def main():

    try:

        ingest_knowledge_base()

        return 0

    except Exception as error:

        print(
            "Knowledge ingestion failed:",
            type(error).__name__
        )

        return 1

    finally:

        close_qdrant_client()


if __name__ == "__main__":

    raise SystemExit(main())
