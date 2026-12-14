import hashlib
import json
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

from backend.services.embeddings import (
    generate_embeddings,
    MODEL_NAME,
    EMBEDDING_DIMENSION
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

INDEX_DIR = PROJECT_ROOT / "models" / "semantic_index"

TRAIN_PATH = PROCESSED_DIR / "train.csv"


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df = pd.read_csv(TRAIN_PATH)

    metadata = train_df[
        ["instruction", "intent", "category"]
    ].copy().reset_index(drop=True)

    metadata.insert(
        0,
        "ticket_id",
        range(len(metadata))
    )

    assert metadata.notna().all().all()

    texts = metadata["instruction"].tolist()

    print("Embedding model:", MODEL_NAME)

    print("Training requests:", len(texts))

    print("Generating embeddings...")

    start_time = perf_counter()

    embeddings = generate_embeddings(
        texts,
        batch_size=32,
        show_progress=True
    )

    elapsed = perf_counter() - start_time

    assert embeddings.shape == (
        len(metadata),
        EMBEDDING_DIMENSION
    )

    assert np.isfinite(embeddings).all()

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5
    )

    embedding_path = (
        INDEX_DIR / "train_embeddings.npy"
    )

    metadata_path = (
        INDEX_DIR / "ticket_metadata.csv"
    )

    np.save(
        embedding_path,
        embeddings
    )

    metadata.to_csv(
        metadata_path,
        index=False
    )

    manifest = {
        "index_version": "1.0.0",
        "embedding_model": MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "number_of_tickets": len(metadata),
        "normalized": True,
        "data_type": str(embeddings.dtype),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_data_sha256": file_hash(TRAIN_PATH),
        "embeddings_sha256": file_hash(embedding_path),
        "metadata_sha256": file_hash(metadata_path),
        "encoding_time_seconds": round(elapsed, 4)
    }

    with open(
        INDEX_DIR / "index_manifest.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print("\nSemantic index created successfully.")

    print("Embedding shape:", embeddings.shape)

    print("Data type:", embeddings.dtype)

    print(
        "Encoding time:",
        round(elapsed, 2),
        "seconds"
    )

    print(
        "Embedding size:",
        round(embeddings.nbytes / 1024**2, 2),
        "MiB"
    )

    print("Index directory:", INDEX_DIR)


if __name__ == "__main__":

    main()