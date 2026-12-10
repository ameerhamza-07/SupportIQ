
"""Prepare SupportIQ classification datasets."""

import json
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

from backend.services.preprocessing import preprocess_text


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "bitext_customer_support.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42

REQUIRED_COLUMNS = [
    "instruction",
    "category",
    "intent"
]


def load_data():

    df = pd.read_csv(RAW_PATH)

    missing_columns = (
        set(REQUIRED_COLUMNS) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print(f"Loaded {len(df)} records.")

    return df


def clean_data(df):

    df = df[REQUIRED_COLUMNS].copy()

    df = df.dropna(
        subset=REQUIRED_COLUMNS
    )

    df["clean_text"] = (
        df["instruction"].apply(preprocess_text)
    )

    df = df[
        df["clean_text"].ne("")
    ].copy()

    category_counts = (
        df.groupby("clean_text")["category"]
        .nunique()
    )

    intent_counts = (
        df.groupby("clean_text")["intent"]
        .nunique()
    )

    conflicts = (
        set(category_counts[category_counts > 1].index)
        |
        set(intent_counts[intent_counts > 1].index)
    )

    df = df[
        ~df["clean_text"].isin(conflicts)
    ].copy()

    df = df.drop_duplicates(
        subset=["clean_text"]
    ).reset_index(drop=True)

    print(f"Cleaned records: {len(df)}")

    return df[
        ["instruction", "clean_text", "category", "intent"]
    ]


def split_data(df):

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["intent"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["intent"]
    )

    return train_df, val_df, test_df


def validate_splits(df, train_df, val_df, test_df):

    train_texts = set(train_df["clean_text"])
    val_texts = set(val_df["clean_text"])
    test_texts = set(test_df["clean_text"])

    if (
        train_texts & val_texts
        or train_texts & test_texts
        or val_texts & test_texts
    ):
        raise ValueError("Data leakage detected.")

    if len(train_df) + len(val_df) + len(test_df) != len(df):
        raise ValueError("Incorrect partition sizes.")

    expected_intents = set(df["intent"])

    for partition in [train_df, val_df, test_df]:

        if set(partition["intent"]) != expected_intents:
            raise ValueError("Missing intents in partition.")

    print("Dataset validation passed.")


def save_mapping(train_df):

    mapping_counts = (
        train_df.groupby("intent")["category"]
        .nunique()
    )

    if (mapping_counts > 1).any():
        raise ValueError(
            "An intent belongs to multiple categories."
        )

    mapping = (
        train_df[["intent", "category"]]
        .drop_duplicates()
        .set_index("intent")["category"]
        .to_dict()
    )

    with open(
        MODELS_DIR / "intent_to_category.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            mapping,
            file,
            indent=4,
            sort_keys=True
        )


def main():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    raw_df = load_data()

    cleaned_df = clean_data(raw_df)

    train_df, val_df, test_df = split_data(cleaned_df)

    validate_splits(
        cleaned_df,
        train_df,
        val_df,
        test_df
    )

    cleaned_df.to_csv(
        PROCESSED_DIR / "bitext_cleaned.csv",
        index=False
    )

    train_df.to_csv(
        PROCESSED_DIR / "train.csv",
        index=False
    )

    val_df.to_csv(
        PROCESSED_DIR / "validation.csv",
        index=False
    )

    test_df.to_csv(
        PROCESSED_DIR / "test.csv",
        index=False
    )

    save_mapping(train_df)

    print("\nData preparation completed.")

    print(f"Training: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Testing: {len(test_df)}")


if __name__ == "__main__":
    main()
