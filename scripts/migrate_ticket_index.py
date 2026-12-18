
import json
import hashlib
import argparse

from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

from backend.services.qdrant_client import (
    get_qdrant_client,
    load_qdrant_settings,
    close_qdrant_client
)

from backend.services.vector_schema import (
    TICKET_COLLECTION
)

from backend.services.vector_collections import (
    ensure_collection
)

from backend.services.vector_points import (
    iter_ticket_points
)

from backend.services.vector_store import (
    upsert_points,
    count_points
)

from backend.services.semantic_search import (
    load_semantic_index
)

from backend.services.vector_ingestion import (
    iter_batches,
    retry_operation,
    build_migration_fingerprint,
    save_checkpoint,
    load_checkpoint
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "migration"
    / "ticket_migration.json"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "docs"
    / "evaluation"
    / "ticket_migration_report.json"
)

BATCH_SIZE = 128


def migrate(restart=False):

    embeddings, metadata, manifest = (
        load_semantic_index()
    )

    total_points = len(embeddings)

    total_batches = (
        total_points + BATCH_SIZE - 1
    ) // BATCH_SIZE

    settings = load_qdrant_settings()

    cluster_fingerprint = hashlib.sha256(
        settings.url.encode("utf-8")
    ).hexdigest()

    identity = {
        "collection": TICKET_COLLECTION.name,
        "cluster_fingerprint": cluster_fingerprint,
        "embedding_model": manifest["embedding_model"],
        "embeddings_sha256": manifest["embeddings_sha256"],
        "metadata_sha256": manifest["metadata_sha256"],
        "total_points": total_points,
        "batch_size": BATCH_SIZE
    }

    fingerprint = build_migration_fingerprint(
        identity
    )

    client = get_qdrant_client()

    ensure_collection(
        schema=TICKET_COLLECTION,
        client=client
    )

    initial_count = count_points(
        TICKET_COLLECTION.name,
        client=client
    )

    if initial_count > total_points:
        raise RuntimeError(
            "Remote collection contains unexpected points."
        )

    if restart:

        CHECKPOINT_PATH.unlink(
            missing_ok=True
        )

    checkpoint = load_checkpoint(
        CHECKPOINT_PATH,
        fingerprint,
        total_points,
        BATCH_SIZE
    )

    completed_batches = checkpoint[
        "completed_batches"
    ]

    resumed_points = checkpoint[
        "submitted_points"
    ]

    if initial_count < resumed_points:

        raise RuntimeError(
            "Remote count is below checkpoint progress. "
            "Inspect the collection before restarting."
        )

    print("Total points:", total_points)
    print("Total batches:", total_batches)
    print("Existing remote points:", initial_count)
    print("Completed batches:", completed_batches)

    points = iter_ticket_points(
        embeddings,
        metadata
    )

    start_time = perf_counter()

    for batch_number, batch in enumerate(
        iter_batches(points, BATCH_SIZE),
        start=1
    ):

        if batch_number <= completed_batches:
            continue

        result = retry_operation(
            lambda: upsert_points(
                collection_name=TICKET_COLLECTION.name,
                points=batch,
                client=client
            )
        )

        if result["status"] != "completed":
            raise RuntimeError(
                "Batch was not completed."
            )

        submitted_points = min(
            batch_number * BATCH_SIZE,
            total_points
        )

        checkpoint = {
            "fingerprint": fingerprint,
            "completed_batches": batch_number,
            "submitted_points": submitted_points,
            "updated_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        save_checkpoint(
            CHECKPOINT_PATH,
            checkpoint
        )

        progress = (
            submitted_points / total_points
        ) * 100

        elapsed = perf_counter() - start_time

        session_points = (
            submitted_points - resumed_points
        )

        throughput = (
            session_points / max(elapsed, 1e-9)
        )

        remaining = (
            total_points - submitted_points
        )

        eta = remaining / max(throughput, 1e-9)

        print(
            f"Batch {batch_number}/{total_batches} | "
            f"{submitted_points}/{total_points} | "
            f"{progress:.2f}% | "
            f"{throughput:.2f} points/s | "
            f"ETA {eta:.1f}s",
            flush=True
        )

    elapsed = perf_counter() - start_time

    final_count = retry_operation(
        lambda: count_points(
            TICKET_COLLECTION.name,
            client=client
        )
    )

    if final_count != total_points:

        raise RuntimeError(
            f"Expected {total_points} points, "
            f"found {final_count}."
        )

    session_points = total_points - resumed_points

    report = {
        "report_version": "1.0.0",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "migration_fingerprint": fingerprint,
        "identity": identity,
        "initial_count": initial_count,
        "final_count": final_count,
        "total_batches": total_batches,
        "completed_batches": checkpoint[
            "completed_batches"
        ],
        "resumed_points": resumed_points,
        "session_submitted_points": session_points,
        "session_duration_seconds": elapsed,
        "session_throughput": (
            session_points / max(elapsed, 1e-9)
        ),
        "status": "ingested_pending_integrity_check"
    }

    save_checkpoint(
        REPORT_PATH,
        report
    )

    print(json.dumps(report, indent=4))

    print("Migration completed.")
    print("Integrity verification still required.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--restart",
        action="store_true",
        help="Reset checkpoint and resubmit all points."
    )

    args = parser.parse_args()

    try:

        migrate(restart=args.restart)

        return 0

    except KeyboardInterrupt:

        print(
            "\nMigration interrupted. "
            "Saved progress can be resumed."
        )

        return 130

    except Exception as error:

        print(
            "Migration stopped:",
            type(error).__name__
        )

        return 1

    finally:

        close_qdrant_client()


if __name__ == "__main__":

    raise SystemExit(main())
