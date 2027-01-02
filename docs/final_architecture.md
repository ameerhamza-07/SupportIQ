# SupportIQ — final architecture

## Purpose

Agent-facing customer support copilot. It assists agents with ticket triage and policy-supported draft responses; it does not automatically send customer replies.

## Live application (on demand)
```mermaid
flowchart TD
    A[Authenticated agent browser] --> F[Tailscale Funnel HTTPS]
    F --> N[nginx and React on Azure]
    N --> API[FastAPI - auth and request limits]
    API --> ML[Local classification and NLP]
    ML --> U[Confidence and OOD checks]
    U --> RET[Semantic and policy retrieval]
    RET --> Q[Qdrant Cloud]
    RET --> L[Gemini draft generation]
    L --> G[Grounding and safety assessment]
    G --> H[Mandatory human review]
    U -->|Uncertain| H
    API --> DB[PostgreSQL - persistent workflow records]
    H -->|Decision through API| DB
```

Conceptual flow: policy retrieval and guardrails may reject or escalate before drafting; the diagram does not prescribe exact implementation order. PostgreSQL and backend ports remain internal to the deployed stack. The VM is CPU-only: Standard B2as v2, 2 vCPUs, 8 GiB RAM, 64 GiB Standard SSD, Ubuntu 24.04 LTS, Central India. Docker Compose orchestrates backend, database and frontend. See [deployment details](../deployment/README.md).

## Static portfolio
```mermaid
flowchart LR
    B[Recruiter browser] --> P[GitHub Pages]
    P --> S[Static React assets]
    S --> X[Fictional scenarios and prewritten drafts]
    X --> D[Local review decision]
```
No live backend, secrets, database or inference. Read-only historical aggregate metrics are bundled; decisions reset on reload. CSP prohibits network connections. The browser test checked only static assets during the simulated workflow.

## Verified technical achievements
| Metric | Result | Context |
|---|---:|---|
| Holdout intent accuracy | 83.95% | 81 in-domain holdout samples |
| Holdout macro F1 | 81.74% | Independent holdout |
| Selective accuracy | 100.00% | 40 accepted of 81; 49.38% coverage |
| OOD rejection | 100.00% | 30 out-of-domain cases |
| Grounding precision | 100.00% | 6 TP, 0 FP; 20 cases |
| Grounding recall | 60.00% | 4 FN; 20 cases |
| Safety accuracy | 93.33% | 14/15 cases |
| Unsafe detection | 100.00% | 8 unsafe cases in the 15-case set |

- 16,879 ticket embeddings, 384 dimensions; 51 chunks and 11 policy documents.
- Persistent PostgreSQL schema, authenticated API, manual-only workflow and public HTTPS ingress implemented.
- Five regression/build commands passed during Lesson 1; individual fresh test counts were not captured. Earlier counts are historical, not a new measurement.
- Static Pages workflow passed on `511a258`, 33 seconds (observed run, not an app latency benchmark).
- Nine anonymous endpoint probes returned HTTP 401 in Stage 11; not a complete penetration test.
- No new Gemini request or retraining required for this release lesson.

## Limitations

- Selective accuracy is 100% at 49.38% coverage; abstained predictions require human triage.
- Grounding: 6 true positives, 0 false positives, 10 true negatives, 4 false negatives. Precision is 100%, recall 60% on only 20 cases. Automated claim support and human faithfulness are distinct measures.
- Safety: 14/15 correct decisions, 8/8 unsafe examples blocked; small sample, not proof of universal protection.
- The knowledge base contains a limited number of policy documents; coverage and policy freshness matter.
- Historical latency tests used different workloads. They do not establish total live request latency or production capacity.
- Single burstable CPU VM; no high availability, demonstrated SLA, concurrent-user capacity or restore-tested production backups. Azure stops serving when deallocated. Pages has its own service limitations.
- Shared API keys rather than individual identities; keep keys private, rotate compromised keys and use short-lived/per-user auth for a production evolution.
- Public portfolio is deliberately simulated, not evidence of live model outputs.
- No customer portal or automatic customer response. Human approval is mandatory.

## Evidence
[Stage 12 evaluation report](evaluation/stage12_lesson1_report.json) · [Portfolio workflow](portfolio_demo.md) · [Live deployment](../deployment/README.md)
