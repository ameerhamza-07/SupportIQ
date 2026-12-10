# SupportIQ Dataset Documentation

## Primary Dataset

- Name: Customer Support Ticket Dataset
- Source: Kaggle
- URL: https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset
- Format: CSV
- License: Pending verification
- Number of records: Pending inspection
- Number of columns: Pending inspection
- Data generation methodology: Pending verification

## Intended Usage

- Customer support ticket classification
- Ticket priority analysis
- Exploratory data analysis
- Historical ticket retrieval
- Support analytics

## Data Storage

Original datasets are stored in `data/raw/`.

Processed datasets will be stored in `data/processed/`.

## Data Privacy

Customer names, email addresses and other personally identifiable information will not be used as model inputs or exposed in public notebook outputs.

## Data Quality

Dataset quality, label consistency, missing values, duplicates and potential data leakage will be evaluated before model training.

## Limitations

The dataset's representativeness and suitability for real-world customer support prediction must be evaluated before drawing conclusions about model performance.

## Initial Dataset Quality Assessment

The Kaggle Customer Support Ticket Dataset contains 8,469 records and 17 columns.

Exploratory data analysis identified the following concerns:

- 392 duplicate ticket description occurrences.
- 8,077 unique ticket descriptions.
- 42 descriptions associated with conflicting category labels.
- All 8,469 descriptions contain curly-brace placeholders.
- The chi-square test between ticket subjects and ticket categories produced a p-value of approximately 0.980737.
- Ticket categories are distributed nearly uniformly across ticket subjects.

These findings raise concerns regarding the semantic consistency and predictive usefulness of the classification labels.

## Revised Dataset Strategy

The Kaggle dataset will be retained for demonstration analytics and ticket management, subject to license and privacy verification.

The Bitext Customer Support LLM Chatbot Training Dataset will be evaluated as an alternative source for supervised category and intent classification.

Source: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

The Bitext dataset will undergo missing value analysis, duplicate detection, label consistency checks, template analysis and manual validation before model development.

Priority determination will initially use explicit business rules rather than relying on unvalidated priority labels.

This decision prioritizes data quality, model reliability and real-world applicability over simply achieving high evaluation scores.

## Bitext Dataset Preprocessing Results

The Bitext Customer Support dataset was selected as the primary candidate for supervised customer intent classification.

### Dataset Summary

| Metric | Value |
|---|---:|
| Original records | 26,872 |
| Processed records | 24,113 |
| Removed records | 2,759 |
| Data retention | 89.73% |
| Categories | 11 |
| Intents | 27 |
| Conflicting normalized category labels | 0 |
| Conflicting normalized intent labels | 0 |

### Preprocessing Pipeline

- Unicode normalization
- Template placeholder normalization
- Lowercasing
- Negative contraction expansion
- Whitespace normalization
- Missing and empty instruction removal
- Conflicting label detection
- Normalized text deduplication

### Dataset Partitioning

The processed dataset uses a reproducible, stratified 70:15:15 training, validation and testing split with a random seed of 42.

The initial evaluation partitions contain 16,879 training records, 3,617 validation records and 3,617 testing records.

Exact normalized text overlap between partitions is checked automatically.

### Classification Architecture

Each of the 27 intents maps to exactly one of the 11 categories. The proposed architecture uses an intent classifier and a deterministic intent-to-category mapping.

### Limitations

The Bitext dataset contains synthetic linguistic variations and template placeholders. Exact deduplication does not eliminate all near-duplicate or template-related leakage.

Independent manually written customer requests and additional group-aware evaluation will be used to assess generalization.

### Reproducibility

The complete data preparation pipeline can be executed from the project root using:

`python -m scripts.prepare_data`

Preprocessing behavior can be verified using:

`python -m pytest tests/test_preprocessing.py -v`