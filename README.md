# SupportIQ – AI Customer Support Automation System

SupportIQ is an end-to-end AI-powered customer support automation platform designed to streamline customer service operations through machine learning, natural language processing and generative AI.

## Problem Statement

Businesses receive large volumes of customer support tickets that require manual classification, prioritization and resolution. SupportIQ aims to reduce repetitive work by automating ticket analysis and generating responses grounded in company knowledge bases.

## Planned Features

- Automatic support ticket classification
- Ticket prioritization
- Customer sentiment analysis
- Semantic search and similar ticket retrieval
- Retrieval-Augmented Generation (RAG)
- AI-generated support responses
- Human-in-the-loop escalation
- Customer and support agent interfaces
- Support analytics dashboard
- Cloud deployment

## Planned Technology Stack

| Component | Technology |
|---|---|
| Programming | Python, SQL |
| Machine Learning | scikit-learn |
| NLP | Sentence Transformers |
| Generative AI | Gemini API, LangChain |
| Vector Database | Qdrant |
| Database | PostgreSQL |
| Backend | FastAPI |
| Frontend | Streamlit |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Deployment | Render, Streamlit Community Cloud |

## Project Status

Currently under development as a project-based AI engineering learning initiative.

## Development Roadmap

- [ ] Project setup
- [ ] Data collection and preprocessing
- [ ] Machine learning pipeline
- [ ] Embeddings and semantic search
- [ ] RAG pipeline
- [ ] Backend development
- [ ] Database integration
- [ ] Frontend development
- [ ] Docker containerization
- [ ] Cloud deployment
- [ ] Testing and monitoring

## Stage 3 — Customer Ticket Intelligence

SupportIQ implements a hybrid AI architecture combining traditional machine learning, pretrained transformers and deterministic business rules.

### Implemented Features

- Multiclass intent classification across 27 customer support intents.
- Automatic mapping to 11 support categories.
- Combined word and character TF-IDF feature extraction.
- Tuned Logistic Regression classifier.
- Confidence-based human escalation.
- Rule-based ticket priority and risk detection.
- Pretrained RoBERTa sentiment analysis.
- Persistent model serialization and metadata.
- Reusable backend inference services.
- Automated unit and integration tests.

### Reproduce the Model

```bash
python -m scripts.prepare_data
python -m scripts.train_model
```

### Run the Local Application

```bash
python -m backend.main
```

### Run Tests

```bash
python -m pytest -v
```

### Model Performance

| Metric | Result |
|---|---:|
| Synthetic validation Macro F1 | 99.89% |
| Independent development Macro F1 | 57.05% |
| Independent category accuracy | 75.56% |
| Selective classification accuracy | 95.24% |
| Selective classification coverage | 15.56% |

The current classifier is a provisional baseline. Independent evaluation revealed a significant generalization gap, motivating future semantic embedding-based improvements.

See `docs/model_card.md` for detailed evaluation results and limitations.


## Semantic Ticket Intelligence

SupportIQ uses pretrained sentence embeddings and supervised intent classification to understand customer support requests.

### Architecture

- Sentence encoder: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- Primary semantic classifier: Dense Logistic Regression
- Secondary classifier: KNN (K=10)
- Semantic retrieval: Exact cosine similarity search
- Supported intents: 27
- Supported categories: 11
- Indexed training requests: 16,879
- Reliability policy: Confidence, predictive entropy, semantic similarity and human escalation

### Development Evaluation

| Metric | TF-IDF Baseline | Semantic Pipeline |
|---|---:|---:|
| Intent Accuracy | 59.26% | 82.96% |
| Macro F1 | 57.05% | 82.22% |
| ID Coverage | 15.56% | 56.30% |
| Selective Accuracy | 95.24% | 96.05% |
| OOD False Acceptance Rate | Not evaluated | 4.00% |

These results were obtained using 135 manually authored supported development requests and, for OOD evaluation, 50 unsupported development requests.

The semantic model and reliability policy are provisional. Development metrics should not be interpreted as independently validated production performance.

### Reliability Thresholds

- Minimum classifier confidence: 0.80
- Maximum normalized predictive entropy: 0.30
- Minimum cosine similarity: 0.50
- Mandatory model agreement: Disabled
- Human-agent escalation: Enabled

### Run Semantic Ticket Intelligence

```bash
python -m backend.main --classifier semantic
```

### Run Automated Tests

```bash
python -m pytest -v
```

### Limitations

The system uses synthetic training data and manually authored evaluation examples. Near-domain unsupported requests and closely related intents remain challenging.

Accepted intent predictions do not authorize autonomous refunds, payments, account modifications or other customer operations. High-priority requests and uncertain predictions require human review.

### Stage 4 — Frozen Holdout Evaluation

The semantic classifier and reliability policy were evaluated on a fresh manually authored holdout dataset containing 81 supported requests across 27 intents and 30 unsupported requests.

| Metric | Holdout Result |
|---|---:|
| Intent Accuracy | 83.95% |
| Macro F1 | 81.74% |
| Supported Request Coverage | 49.38% |
| Selective Accuracy | 100% (40/40) |
| OOD False Acceptance Rate | 0% (0/30) |
| OOD Rejection Rate | 100% |
| Mean Semantic Inference Latency | 28.62 ms |
| P95 Latency | 39.29 ms |
| Sequential Throughput | 34.94 requests/sec |

The evaluation used a frozen classifier and reliability policy without further threshold optimization.

The semantic backend met all predefined project-level promotion criteria. Independent priority detection and human escalation mechanisms remain active.

These results are based on a limited manually authored holdout and local CPU inference. They do not guarantee equivalent performance on real-world customer traffic.

Known limitations include fine-grained intent confusion, near-domain unsupported operations and limited multilingual evaluation.


## Vector Database Infrastructure

SupportIQ uses Qdrant Cloud as its dedicated vector retrieval infrastructure.

### Configuration

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector dimension: 384
- Distance metric: Cosine
- Deployment: Qdrant Managed Cloud
- Initial transport: REST over HTTPS
- Python SDK: `qdrant-client`

### Database Connection

The reusable Qdrant client service provides:

- Environment-based credential management
- Configuration validation
- Lazy client initialization and caching
- Authenticated connectivity checks
- Request latency measurement
- Exception handling
- Explicit resource cleanup

### Environment Variables

Configure the following variables in the local `.env` file:

```dotenv
QDRANT_URL=
QDRANT_API_KEY=
QDRANT_TIMEOUT=30
QDRANT_PREFER_GRPC=false
```

Never commit real API credentials to version control.

### Health Check

```bash
python -m scripts.check_qdrant
```

### Testing

```bash
python -m pytest tests/test_qdrant_client.py -v
```

Automated tests use mocked clients and embedded in-memory Qdrant instances to avoid requiring cloud credentials.

The existing exact semantic search and classification reliability policy remain unchanged until cloud retrieval has been evaluated.
### Stage 5.5 — Full Semantic Index Migration

Successfully migrated the complete SupportIQ semantic ticket index to Qdrant Cloud using a reliable, resumable batch ingestion pipeline.

#### Migration results

| Metric | Result |
|---|---:|
| Total ticket embeddings | 16,879 |
| Embedding dimensions | 384 |
| Batch size | 128 |
| Completed batches | 132 |
| Migration duration | 300.55 seconds |
| Ingestion throughput | 56.16 points/sec |
| Raw vector storage | 24.73 MiB |
| Estimated JSON volume | 132.31 MiB |
| Verified vectors and payloads | 16,879 |
| Maximum vector error | 1.27 × 10⁻⁸ |
| Minimum cosine similarity | Approximately 1.0 |
| Intent distribution validation | 27/27 |
| Category distribution validation | 11/11 |
| Sample exact retrieval Recall@10 | 100% |
| HNSW indexed vectors | 13,440 |
| Collection status | Green |
| Automated tests | All passed |

#### Engineering features

- Batch vector ingestion
- Idempotent upsert operations
- Transient error detection
- Exponential backoff with jitter
- Resumable migration checkpoints
- SHA-256 dataset fingerprinting
- Atomic checkpoint replacement
- Complete remote vector and payload verification
- Metadata distribution validation
- HNSW indexing inspection
- Local and cloud exact retrieval comparison

#### Run migration

```bash
python -m scripts.migrate_ticket_index
```

#### Run automated tests

```bash
python -m pytest -v
```

The complete ticket collection has been migrated and verified. Approximate nearest-neighbor benchmarking and production retrieval integration remain pending. The local semantic classification pipeline is retained until these evaluations are completed.


### Stage 5.6 — Knowledge Base Creation and Document Chunking

Implemented a complete fictional ShopEase policy knowledge base to support grounded response generation through Retrieval-Augmented Generation (RAG).

#### Knowledge base statistics

| Metric | Result |
|---|---:|
| Policy documents | 11 |
| Knowledge categories | 11 |
| Supported customer intents | 27 |
| Knowledge chunks | 51 |
| Embedding dimensions | 384 |
| Minimum chunk tokens | 37 |
| Maximum chunk tokens | 72 |
| Average chunk tokens | 47.49 |
| Total embedding input tokens | 2,422 |
| Chunking duration | 0.0452 seconds |
| Embedding generation time | 0.6236 seconds |
| Raw vector storage | 76.5 KiB |
| Cloud ingestion time | 2.206 seconds |
| Verified knowledge points | 51 |
| Maximum vector error | 7.32 × 10⁻⁹ |

#### Knowledge retrieval evaluation

| Metric | Result |
|---|---:|
| Development queries | 15 |
| Section Hit@1 | 80% |
| Section Hit@3 | 100% |
| Section Hit@5 | 100% |
| Document Hit@5 | 100% |
| MRR@5 | 88.89% |
| Mean retrieval latency | 291.45 ms |
| Median retrieval latency | 254.68 ms |
| P95 retrieval latency | 434.76 ms |

#### Engineering features

- Authoritative fictional e-commerce policy documents
- Complete coverage of supported customer intents
- SHA-256 document fingerprint validation
- Structure-aware document chunking
- Sentence-aware packing and token-window fallback
- Token-limit validation using the MiniLM tokenizer
- Deterministic UUIDv5 point identifiers
- Document versioning and source metadata
- Normalized semantic embeddings
- Idempotent Qdrant ingestion
- Complete remote vector and payload verification
- Metadata-filtered retrieval
- Retrieval relevance and latency evaluation
- Automated unit testing

#### Generate the knowledge base

```bash
python -m scripts.create_knowledge_base
```

#### Ingest the knowledge base

```bash
python -m scripts.ingest_knowledge_base
```

#### Run tests

```bash
python -m pytest -v
```

All knowledge base integrity checks and automated tests passed. The initial retrieval evaluation uses 15 manually authored development queries and does not establish production-level retrieval reliability.

The knowledge base is ready for extended retrieval evaluation and subsequent RAG integration.


### Stage 5.7 — Retrieval Evaluation and Optimization

- Benchmarked exact and approximate vector retrieval using 185 evaluation queries and 925 cloud requests.
- Evaluated HNSW search configurations with ef values of 32, 64, 128 and 256.
- Achieved 100% Recall@10 using Qdrant exact search.
- Achieved 98.76% Recall@10 using HNSW with ef=256.
- Retained local exact retrieval for classification reliability because no ANN configuration satisfied every predefined acceptance criterion.
- Evaluated dense, BM25 lexical and hybrid knowledge retrieval across 45 queries.
- Selected dense retrieval with Recall@3 of 92.22%, MRR@3 of 86.30% and complete evidence coverage of 91.11%.
- Identified evidence exclusion caused by predicted category filtering.
- Evaluated unsupported queries and documented the limitations of similarity-based evidence detection.
- Preserved all existing ticket and knowledge collection data.
- Passed all automated tests.

### Stage 5 — Vector Databases and Knowledge Base

Implemented a production-oriented semantic retrieval infrastructure for SupportIQ.

**Key capabilities**

- Qdrant Cloud integration with 384-dimensional normalized embeddings.
- Migration and integrity verification of 16,879 ticket vectors.
- Versioned ShopEase knowledge base containing 11 policy documents and 51 knowledge chunks.
- Structure-aware document chunking and deterministic point identifiers.
- Exact and approximate retrieval benchmarking across 185 queries.
- Dense, lexical and hybrid knowledge retrieval evaluation.
- Metadata filtering and evidence exclusion analysis.
- Centralized retrieval configuration and shared query embeddings.
- Structured policy evidence and source references.
- Retry handling and graceful service degradation.
- Integrated ticket intelligence and knowledge retrieval pipeline.

**Evaluation results**

| Metric | Result |
|---|---:|
| Cloud exact Recall@10 | 100% |
| HNSW ef=256 Recall@10 | 98.76% |
| Local exact retrieval mean latency | 6.90 ms |
| Knowledge Recall@3 | 92.22% |
| Knowledge MRR@3 | 86.30% |
| Knowledge NDCG@3 | 86.91% |
| Complete evidence@3 | 91.11% |

Local exact retrieval remains the classification reliability backend. Dense exact retrieval with document-version filtering is the provisional knowledge retrieval strategy.

Automatic customer responses remain disabled until evidence validation and grounded RAG generation are implemented.

## LLM and Prompt Engineering

SupportIQ integrates Google Gemini with retrieved
ShopEase policy evidence to generate structured
customer support drafts.

### Features

- Gemini API integration.
- Pydantic-based structured response validation.
- Policy-aware prompt construction.
- Citation ID validation.
- Application-level token budgeting.
- Bounded retries with exponential backoff.
- Safe fallback and human escalation.
- Sanitized operational logging.
- Token usage and latency monitoring.

### Safety

Generated responses are drafts.

Automatic customer responses remain disabled
until independent evidence and grounding
validation is implemented.

## Retrieval-Augmented Generation

SupportIQ implements a policy-grounded customer
support response generation pipeline.

### Features

- Semantic knowledge retrieval using Qdrant.
- Structured Gemini response generation.
- Policy citation resolution.
- Independent NLI-based claim validation.
- Hybrid exact-match and semantic grounding.
- Numerical and policy consistency checks.
- Prompt injection screening.
- Sensitive information protection.
- Human review and safe customer response projection.

### Evaluation

The system includes development evaluation for:

- Grounding precision, recall and F1-score.
- Response faithfulness.
- Semantic answer relevance.
- Reference-based question coverage.
- Security screening.
- Warm inference latency.

Evaluation reports are available in docs/evaluation/.

### Safety

Generated responses are internal drafts and
require human approval before customer release.

Automatic customer responses are disabled.

### Current Limitations

The NLI model may incorrectly reject valid
paraphrases. Evaluation datasets are limited,
and security screening does not guarantee
protection against every prompt injection.

### Main Pipeline

backend.services.rag_pipeline.run_safe_rag_pipeline


## Stage 8: FastAPI backend and security

Local single-worker HTTP API with agent/customer integration keys, bounded requests and mandatory human approval. See [API setup, security and limitations](docs/api_security.md).

## Stage 9 — Database and human review

See [database workflow and manual review](docs/database_workflow.md).

<!-- supportiq-stage10-start -->
## Stage 10 — Agent frontend

React, Vite and Tailwind provide an authenticated ticket workspace, message history,
explicit AI drafts, manual approval/rejection and approved-only response retrieval.
See [frontend workflow and local verification](docs/frontend_workflow.md).
The shared agent-key interface is localhost-only. No automatic responses are sent.
<!-- supportiq-stage10-end -->

## Cloud Deployment

SupportIQ has been deployed on Microsoft Azure using Docker
and Docker Compose.

- CPU-only Linux VM with 2 vCPUs and 8 GiB RAM.
- FastAPI backend and React frontend.
- Persistent PostgreSQL database.
- Qdrant Cloud and Gemini integration.
- Public HTTPS through Tailscale Funnel.
- API-key authentication and mandatory human approval.
- On-demand availability for live demonstrations.

The application is an agent-facing AI customer support
copilot, not an autonomous customer-facing chatbot.

[Deployment documentation](deployment/README.md)
