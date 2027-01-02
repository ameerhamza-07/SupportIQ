"""Run on the new Linux VM, in the extracted deployment directory, NOT on your PC."""
import getpass
import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit

root = Path.cwd()
if os.name != "posix" or not (root / "compose.cloud.yaml").is_file() or (root / ".git").exists():
    raise SystemExit("Use the extracted cloud bundle directory on the Linux VM, not your Git repo.")
private = root / "secrets"
if private.exists() or private.is_symlink():
    raise SystemExit("Secrets directory already exists; do not overwrite or regenerate database credentials.")

def hidden_key(name):
    value = getpass.getpass(name + ": ").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{12,4096}", value):
        raise SystemExit("Invalid key format. Check the provider dashboard; never paste keys into chat.")
    return value

origin = input("Private Tailscale HTTPS origin (https://hostname.tailnet.ts.net): ").strip().rstrip("/")
u = urlsplit(origin)
if u.scheme != "https" or not u.hostname or not u.hostname.endswith(".ts.net") or u.netloc != u.hostname or u.path or u.query or u.fragment:
    raise SystemExit("Use the exact HTTPS origin from Tailscale Serve.")
qurl = input("Existing Qdrant HTTPS cluster URL: ").strip().rstrip("/")
v = urlsplit(qurl)
if v.scheme != "https" or not v.hostname or v.username or v.password or v.path or v.query or v.fragment or any(ch.isspace() for ch in qurl):
    raise SystemExit("Use the HTTPS cluster origin only.")
qkey = hidden_key("Qdrant read-only key where supported")
gkey = hidden_key("Gemini API key")
model = input("Gemini model [gemini-3.5-flash-lite]: ").strip() or "gemini-3.5-flash-lite"
if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
    raise SystemExit("Invalid model identifier.")

admin_password = secrets.token_urlsafe(40)
app_password = secrets.token_urlsafe(40)
agent = secrets.token_urlsafe(40)
customer = secrets.token_urlsafe(40)
settings = {
    "SUPPORTIQ_DB_HOST": "db", "SUPPORTIQ_DB_PORT": "5432",
    "SUPPORTIQ_DB_NAME": "supportiq", "SUPPORTIQ_DB_USER": "supportiq_app",
    "SUPPORTIQ_DB_PASSWORD": app_password,
    "SUPPORTIQ_AGENT_API_KEY": agent, "SUPPORTIQ_CUSTOMER_API_KEY": customer,
    "SUPPORTIQ_CORS_ORIGINS": origin,
    "QDRANT_URL": qurl, "QDRANT_API_KEY": qkey,
    "GEMINI_API_KEY": gkey, "GEMINI_MODEL": model,
}
# Each file is readable by its designated non-root container through a specific bind.
# Host access is restricted by the 0700 parent. Do not mount the entire secrets directory.
private.mkdir(mode=0o700)
def save(name, content):
    fd = os.open(private / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.chmod(private / name, 0o444)

save("admin_password", admin_password + "\n")
save("app_password", app_password + "\n")
save("backend.env", "".join(f"{key}={value}\n" for key, value in settings.items()))
print("Separate cloud-only database and API credentials created. No secret values printed.")
print("Review any additional non-secret settings from your existing .env.example privately.")
