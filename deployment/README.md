# SupportIQ deployment (Stage 11)

Local topology is in compose.yaml. Cloud VM topology is in compose.cloud.yaml.
The cloud demo has a fresh isolated PostgreSQL 17 database (not the Windows DB),
read-only reviewed artifacts, a separate cache volume, existing app images, and
private HTTPS via Tailscale Serve. No automatic responses. No credentials in Git.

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
This is a single-VM private portfolio deployment, not HA or a public SaaS.
Dedicated managed database, per-user identity, production secret manager,
backups tested by restore, public exposure review and monitoring are future work.
A stopped VM may still incur charges; check billing and remove only deliberate
disposable cloud resources after preserving desired data.
