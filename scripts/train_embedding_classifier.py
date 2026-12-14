
import json
import hashlib
import joblib
import sklearn
import numpy as np

from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter
from sklearn.linear_model import LogisticRegression

from backend.services.semantic_search import (
    load_semantic_index
)

from backend.services.embedding_classifier import (
    build_class_centroids
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    PROJECT_ROOT / "models" / "embedding_classifier"
)


def file_hash(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    embeddings, metadata, manifest = (
        load_semantic_index()
    )

    labels = metadata["intent"].to_numpy()

    # Recover the exact configuration from Lesson 4.5.
    existing_model = joblib.load(
        MODEL_DIR / "dense_lr.joblib"
    )

    parameters = existing_model.get_params()

    model = LogisticRegression(**parameters)

    start = perf_counter()

    model.fit(embeddings, labels)

    training_time = perf_counter() - start

    # Save a candidate without replacing the evaluated model.
    candidate_path = (
        MODEL_DIR / "dense_lr_candidate.joblib"
    )

    joblib.dump(
        model,
        candidate_path,
        compress=3
    )

    metadata_output = {

        "model_version": "1.0.0",

        "algorithm": "Dense Logistic Regression",

        "embedding_model": manifest["embedding_model"],

        "embedding_dimension": embeddings.shape[1],

        "training_samples": len(labels),

        "number_of_classes": len(model.classes_),

        "classes": model.classes_.tolist(),

        "hyperparameters": parameters,

        "semantic_index_sha256": (
            manifest["embeddings_sha256"]
        ),

        "model_sha256": file_hash(candidate_path),

        "sklearn_version": sklearn.__version__,

        "numpy_version": np.__version__,

        "training_time_seconds": training_time,

        "trained_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with open(
        MODEL_DIR / "candidate_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata_output,
            file,
            indent=4
        )

    print("Candidate trained successfully.")

    print("Training shape:", embeddings.shape)

    print("Classes:", len(model.classes_))

    print("Training time:", round(training_time, 4))

    print("Parameters:", parameters)

    print("Candidate saved:", candidate_path)


if __name__ == "__main__":

    main()
