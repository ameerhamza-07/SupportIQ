# SupportIQ deployment (Stage 11)

Local topology is in compose.yaml. Cloud VM topology is in compose.cloud.yaml.
The cloud demo has a fresh isolated PostgreSQL 17 database (not the Windows DB),
read-only reviewed artifacts, a separate cache volume, existing app images, and
HTTPS initially via Tailscale Serve, with public demonstration access via Funnel. No automatic responses. No credentials in Git.

## Local
Start Docker Desktop and the Windows PostgreSQL service; use the original Compose
command from Lesson 11.2. Optional non-commercial private HTTPS preview:
install Tailscale on host and authorized client; enable HTTPS certificates,
review tailnet access rules, then `tailscale serve --bg http://127.0.0.1:8080`.
Verify URL and access. Stop the dedicated Serve endpoint with
`tailscale serve --https=443 http://127.0.0.1:8080 off` when finished.
This is not a cloud-hosted or public production service; use synthetic data only.

## Cloud VM (only after approving provider cost)
Use Ubuntu x86-64, size based on measured inference RSS plus headroom, with SSH
key access and only restricted SSH inbound at the provider firewall. Install
Docker Engine and Compose using https://docs.docker.com/engine/install/ubuntu/
and install Tailscale via https://tailscale.com/download/linux. Authenticate
Tailscale, limit access to intended users, enable HTTPS certificates, identify
your private HTTPS origin. No public 8080/8000/5432 ports.
Transfer only the reviewed deployment bundle and existing image archive via SCP.
Never upload local .env, customer records, a database dump, or HF credential files.

On the VM, extract the reviewed bundle into a new directory outside any Git
checkout, load the images, and run:
```bash
python3 deployment/configure_cloud_demo.py
sudo docker compose --env-file compose.runtime.env -f compose.cloud.yaml config --quiet
sudo docker compose --env-file compose.runtime.env -f compose.cloud.yaml up -d --wait db
sudo docker compose --env-file compose.runtime.env -f compose.cloud.yaml run --rm --no-deps backend python -m scripts.init_database
sudo docker compose --env-file compose.runtime.env -f compose.cloud.yaml up -d --no-build --wait
sudo docker compose --env-file compose.runtime.env -f compose.cloud.yaml ps
sudo tailscale serve --bg http://127.0.0.1:8080
```
If the database bootstrap fails, stop and investigate; do not delete volumes.
Database role is non-superuser. Repeat startup without regenerating secrets.
Use the notebook's HTTPS checks, then manually validate one synthetic ticket
analysis; optional one deliberately requested draft only if quota permits.
Keep backups of the cloud demo DB if valuable; no local data was imported.
This is a single-VM demonstration deployment, not HA or a production SaaS.
Dedicated managed database, per-user identity, production secret manager,
backups tested by restore, public exposure review and monitoring are future work.
A stopped VM may still incur charges; check billing and remove only deliberate
disposable cloud resources after preserving desired data.

## Final Azure deployment

SupportIQ is an on-demand, agent-facing AI customer support
copilot deployed for educational and interview demonstrations.

### Infrastructure

| Component | Configuration |
|---|---|
| Cloud provider | Microsoft Azure for Students |
| Region | Central India |
| VM | Standard B2as v2 |
| CPU | 2 vCPUs |
| Memory | 8 GiB |
| Storage | 64 GiB Standard SSD |
| OS | Ubuntu 24.04 LTS |
| Backend | FastAPI |
| Frontend | React and nginx |
| Database | PostgreSQL 17 |
| Vector database | Qdrant Cloud |
| LLM | Gemini |
| Orchestration | Docker Compose |
| HTTPS | Tailscale Funnel |

### Deployment validation

- CPU-only Docker builds passed.
- Backend image: 2244.5 MiB.
- Frontend image: 86.3 MiB.
- PostgreSQL schema initialization passed.
- All three cloud containers reported healthy.
- HTTPS and authenticated database access passed.
- Nine unauthorized API endpoint checks returned HTTP 401.
- A live synthetic refund ticket produced a grounded AI draft.
- Mandatory human review was enforced.
- Tailscale Funnel reported active public HTTPS.
- External access and ingress validation were reported completed.
- Prior automated regression baseline: 632 passing tests
  and 11 Python subtests.

### Resource measurements

- Local sampled inference container peak: 2987.2 MiB.
- Azure backend post-inference memory: 804.5 MiB.
- Azure frontend memory: 3.65 MiB.
- Azure PostgreSQL memory: 30.2 MiB.
- Available Azure RAM: 6.3 GiB.
- Available disk space: approximately 54 GiB.

The Azure memory measurements are snapshots, not peak-load
benchmarks or concurrent-user capacity guarantees.

### Security

- Separate cloud-only runtime credentials.
- API-key authentication.
- Authenticated rate limit of 10 requests/minute per role.
- Maximum concurrent protected requests: 1.
- Request body limit: 128 KiB.
- nginx ingress throttling.
- Mandatory human approval.
- Automatic replies disabled.
- Internal backend and PostgreSQL ports.

### Live demonstration workflow

1. Start supportiq-vm in Azure Portal.
2. Wait for Docker containers and Tailscale Funnel to start.
3. Open SupportIQ in a browser.
4. Enter the cloud Agent API key privately.
5. Demonstrate classification, RAG and human review.
6. Stop and deallocate the Azure VM after the demonstration.

Visitors do not require Tailscale when Funnel is active.
Tailscale must remain running on the Azure VM.

Public-mode Compose operations must include both
compose.cloud.yaml and compose.public.yaml.

### Limitations

- Single-VM deployment.
- No guaranteed continuous availability.
- No production-scale load testing.
- No restore-tested production backup system.
- No customer-facing frontend.
- No autonomous customer replies.
- Storage and applicable networking charges may continue
  while the VM is deallocated.
