import json
import hashlib
import platform

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MODELS_DIR = PROJECT_ROOT / "models"

MODEL_VERSION = "1.0.0"

CONFIDENCE_THRESHOLD = 0.90

MARGIN_THRESHOLD = 0.15


def build_pipeline():

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32
    )

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        lowercase=False,
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32
    )

    features = FeatureUnion([
        ("word_tfidf", word_vectorizer),
        ("char_tfidf", char_vectorizer)
    ])

    classifier = LogisticRegression(
        C=10.0,
        solver="lbfgs",
        max_iter=1000
    )

    return Pipeline([
        ("features", features),
        ("classifier", classifier)
    ])


def main():

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_path = PROCESSED_DIR / "train.csv"

    train_df = pd.read_csv(train_path)

    val_df = pd.read_csv(
        PROCESSED_DIR / "validation.csv"
    )

    X_train = train_df["clean_text"]
    y_train = train_df["intent"]

    X_val = val_df["clean_text"]
    y_val = val_df["intent"]

    pipeline = build_pipeline()

    print("Training intent classifier...")

    start_time = perf_counter()

    pipeline.fit(X_train, y_train)

    training_time = (
        perf_counter() - start_time
    )

    predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(
        y_val, predictions
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    mapping_df = train_df[
        ["intent", "category"]
    ].drop_duplicates()

    assert mapping_df["intent"].is_unique

    intent_to_category = (
        mapping_df
        .set_index("intent")["category"]
        .to_dict()
    )

    assert set(pipeline.classes_) == set(
        intent_to_category
    )

    model_path = (
        MODELS_DIR / "intent_classifier.joblib"
    )

    joblib.dump(
        pipeline,
        model_path,
        compress=3
    )

    with open(
        MODELS_DIR / "intent_to_category.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            intent_to_category,
            file,
            indent=4,
            sort_keys=True
        )

    metadata = {

        "model_version": MODEL_VERSION,

        "algorithm": "Logistic Regression",

        "feature_extraction":
            "Word and Character TF-IDF",

        "hyperparameters": {
            "C": 10.0,
            "solver": "lbfgs",
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5]
        },

        "trained_at":
            datetime.now(timezone.utc).isoformat(),

        "training_samples": len(train_df),

        "validation_samples": len(val_df),

        "number_of_intents":
            int(y_train.nunique()),

        "number_of_categories":
            len(set(intent_to_category.values())),

        "validation_accuracy":
            float(accuracy),

        "validation_macro_f1":
            float(macro_f1),

        "confidence_threshold":
            CONFIDENCE_THRESHOLD,

        "margin_threshold":
            MARGIN_THRESHOLD,

        "training_time_seconds":
            round(training_time, 4),

        "training_data_sha256":
            hashlib.sha256(
                train_path.read_bytes()
            ).hexdigest(),

        "python_version":
            platform.python_version(),

        "sklearn_version":
            sklearn.__version__,

        "numpy_version":
            np.__version__,

        "joblib_version":
            joblib.__version__
    }

    with open(
        MODELS_DIR / "model_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nTraining completed.")

    print(
        "Validation accuracy:",
        round(accuracy, 4)
    )

    print(
        "Validation Macro F1:",
        round(macro_f1, 4)
    )

    print(
        "Training time:",
        round(training_time, 4),
        "seconds"
    )

    print("Model saved to:", model_path)

    print(
        "Model size:",
        round(
            model_path.stat().st_size / 1024**2,
            2
        ),
        "MiB"
    )


if __name__ == "__main__":
    main()