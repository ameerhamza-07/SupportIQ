# SupportIQ — AI Customer Support Copilot

**[Try the interactive portfolio](https://ameerhamza-07.github.io/SupportIQ/)** · [Architecture](docs/final_architecture.md) · [Deployment guide](deployment/README.md) · [Evaluation evidence](docs/evaluation/stage12_lesson1_report.json)
**[Live AI Application](https://supportiq-vm.tailb34632.ts.net/)**
— Available on request when the Azure VM is running.
Agent API authentication required.

SupportIQ is an end-to-end, agent-facing AI engineering project that classifies support tickets, assesses sentiment and urgency, retrieves relevant policy evidence, and generates grounded response drafts for human review. It combines traditional machine learning, transformer embeddings, vector search, retrieval-augmented generation (RAG), and an authenticated full-stack application.

**Human approval is mandatory.** SupportIQ does not send automatic customer replies or execute customer operations. A customer-facing portal is intentionally out of scope.

## Demonstration

| Mode | What it shows | Availability |
|---|---|---|
| [Public portfolio](https://ameerhamza-07.github.io/SupportIQ/) | Interactive fictional tickets, illustrative analysis, prewritten drafts and local review decisions | Independent of Azure uptime; no credentials required |
| Authenticated live application | Actual ML inference, Qdrant retrieval, Gemini generation and persistent review workflow | On-demand demonstration on an Azure VM |

The static portfolio is a simulation, not a live AI service. It contains no actual customer records or runtime API credentials. For the real application, request a supervised live demonstration.

## Core capabilities

- **Ticket intelligence:** classification across 27 intents and 11 categories, sentiment analysis, rule-based priority and SLA assignment.
- **Uncertainty-aware classification:** confidence, predictive entropy and semantic similarity thresholds; abstention and escalation when evidence is insufficient.
- **Semantic retrieval:** 384-dimensional MiniLM embeddings, local exact similarity search for classification reliability, and Qdrant Cloud for indexed ticket and policy retrieval.
- **Policy-grounded RAG:** versioned fictional ShopEase knowledge base, structured Gemini drafts, source citations, independent claim validation and safety guardrails.
- **Agent workspace:** ticket history, draft review, approval/rejection and approved-response retrieval; automatic replies disabled.
- **Engineering:** FastAPI, persistent PostgreSQL, React/Vite/Tailwind, Docker Compose, HTTPS ingress, API authentication and bounded requests.

## Architecture

```mermaid
flowchart TD
    A[Agent browser] --> F[Tailscale Funnel HTTPS]
    F --> N[nginx / React frontend]
    N --> B[FastAPI authentication and services]
    B --> C[ML classification and NLP]
    C --> U[Confidence and OOD checks]
    U --> R[Policy retrieval]
    R <--> Q[Qdrant Cloud]
    R --> L[Gemini draft]
    L --> G[Grounding and safety checks]
    U -->|Abstain| H[Human triage and review]
    G --> H
    B <--> P[(PostgreSQL)]
    H -->|Record decision through API| B
```

This is a conceptual flow: guardrails can also block a request before generation, and insufficient evidence may halt drafting. PostgreSQL and backend ports are internal to the deployed stack. See [architecture and limitations](docs/final_architecture.md) for details.

The separate GitHub Pages build hosts static React assets and fictional scenarios only; it does not connect to this live architecture.

## Technology stack

| Layer | Technology |
|---|---|
| Language and ML | Python, scikit-learn, TF-IDF baseline, dense logistic regression |
| NLP and embeddings | RoBERTa sentiment analysis, sentence-transformers/all-MiniLM-L6-v2 |
| Retrieval | Local exact cosine search, Qdrant Cloud, versioned knowledge base |
| LLM and grounding | Google Gemini, structured Pydantic responses, NLI and hybrid claim validation |
| Backend and database | FastAPI, SQLAlchemy, PostgreSQL |
| Frontend | React, Vite, Tailwind CSS, nginx |
| Deployment | Docker Compose, Azure Linux VM, Tailscale Funnel |
| Static portfolio | GitHub Pages, GitHub Actions |
| Validation | pytest, frontend unit/contract tests, browser E2E, retrieval and grounding benchmarks |

## Evaluation results

These results are from saved project evaluations, not estimates of production performance.

### Intent classification and reliability

| Metric | Result | Evaluation context |
|---|---:|---|
| Holdout intent accuracy | 83.95% | 81 manually authored in-domain samples |
| Holdout macro F1 | 81.74% | Independent holdout |
| Selective accuracy | 100% | 40 accepted predictions |
| In-domain coverage | 49.38% | 40 of 81 accepted |
| Out-of-domain rejection | 100% | 30 unsupported holdout cases |
| Mean classification latency | 28.62 ms | Historical local CPU evaluation |
| P95 classification latency | 39.29 ms | Historical local CPU evaluation |

The 100% selective accuracy is conditional on acceptance; uncertain requests are escalated. It is not 100% overall accuracy.

### Semantic and policy retrieval

| Metric | Result |
|---|---:|
| Ticket embeddings indexed | 16,879 |
| Embedding dimension | 384 |
| Policy documents / chunks | 11 / 51 |
| Qdrant exact Recall@10 | 100% |
| HNSW Recall@10 (ef=256) | 98.76% |
| Knowledge Recall@3 | 92.22% |
| Knowledge MRR@3 | 86.30% |
| Complete evidence@3 | 91.11% |

Ticket retrieval benchmarks used 185 evaluation queries. Extended knowledge retrieval compared dense, lexical and hybrid methods across 45 queries. Local exact retrieval was retained for classification reliability because ANN did not satisfy every predefined acceptance criterion.

### Grounding and safety

| Metric | Result | Evaluation context |
|---|---:|---|
| Grounding precision | 100% | 6 true positives, 0 false positives; 20 cases |
| Grounding recall | 60% | 4 false negatives; 20 cases |
| Grounding F1 | 75% | 20 cases |
| Safety accuracy | 93.33% | 14 correct decisions out of 15 |
| Unsafe request detection | 100% | 8 unsafe cases; none missed in this set |

The small labeled sets do not establish immunity to prompt injection, universal factual correctness or production-level model performance. Conservative grounding can reject genuinely supported responses.

## Deployment and validation

The live application was deployed to Azure for Students in Central India on an Ubuntu 24.04 LTS **Standard B2as v2** VM with 2 vCPUs, 8 GiB RAM and 64 GiB Standard SSD. Docker Compose runs the frontend, FastAPI backend and persistent PostgreSQL database. Public HTTPS uses Tailscale Funnel, while protected APIs require application-level authentication.

- All three cloud containers reported healthy during Stage 11; PostgreSQL schema initialization passed.
- Nine unauthenticated protected endpoint probes returned HTTP 401.
- A synthetic refund example demonstrated a grounded draft and mandatory human review.
- All five Stage 12.1 regression/build checks passed: Python tests, Python dependency compatibility, frontend tests, production build and browser E2E.
- Static desktop/mobile browser validation and content security policy checks passed.
- GitHub Pages build and deployment succeeded in 33 seconds at commit `511a258`; subsequent public page verification returned HTTP 200.

These are observed project checks, not penetration testing, load testing, uptime guarantees or a fresh live-inference benchmark. The final evaluation's optional cloud smoke test was skipped.

## Run the static portfolio locally

Prerequisites: Node.js compatible with the frontend package and its lockfile.

```powershell
cd frontend
npm ci
npx --no-install vite build --config portfolio-demo/vite.config.js
node --test portfolio-demo/check.mjs
npx --no-install vite preview --config portfolio-demo/vite.config.js --host 127.0.0.1 --port 4173 --strictPort
```

Open <http://127.0.0.1:4173/>. The browser test uses Microsoft Edge by default on Windows; see the [portfolio guide](docs/portfolio_demo.md) for details.

For the authenticated live system, follow the [deployment guide](deployment/README.md). Keep API keys and database credentials private. Never commit real environment files or display shared keys in recordings.

## Repository guide

| Path | Purpose |
|---|---|
| `backend/` | ML/NLP, retrieval, RAG, API and workflow services |
| `frontend/` | Agent workspace |
| `frontend/portfolio-demo/` | Isolated static demonstration |
| `knowledge_base/` | Versioned fictional policy documents |
| `models/` | Model artifacts and metadata (as applicable) |
| `tests/` | Python test suite |
| `scripts/` | Data, model and operational utilities |
| `notebooks/` | Development and evaluation workflow |
| `docs/evaluation/` | Evaluation reports and benchmark results |
| `deployment/` | Cloud configuration and deployment instructions |

Additional documentation: [API security](docs/api_security.md) · [Database and manual review](docs/database_workflow.md) · [Frontend workflow](docs/frontend_workflow.md) · [Portfolio guide](docs/portfolio_demo.md).

## Limitations and future directions

- Limited synthetic/manually authored evaluation datasets and fictional policy coverage; real-world generalization requires additional validation.
- Conservative uncertainty and grounding policies trade acceptance coverage for reliability.
- No demonstrated production-scale concurrency, high availability, service SLA or restore-tested production backups.
- A single burstable CPU VM and external services introduce resource and latency constraints.
- Shared API keys are suitable for controlled demonstrations, not individual production identity management.
- Future work could include broader multilingual and near-domain evaluation, per-user authentication, load testing, observability and backup recovery testing.

## Project status

The 12-stage implementation roadmap is complete, including machine learning, retrieval, RAG, backend, database, agent frontend, cloud deployment and independent public portfolio. SupportIQ is an educational AI engineering portfolio project for controlled demonstrations, not a production customer-support service.
