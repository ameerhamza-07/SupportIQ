#!/bin/sh
# Run by the official Postgres image ONLY on a fresh database volume.
# App role is never a superuser, and the admin password never reaches the API.
set -eu
APP_DB_PASSWORD="$(cat /run/secrets/app_password)"
export APP_DB_PASSWORD
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname supportiq <<'SQL'
\getenv app_password APP_DB_PASSWORD
CREATE ROLE supportiq_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD :'app_password';
ALTER DATABASE supportiq OWNER TO supportiq_app;
ALTER SCHEMA public OWNER TO supportiq_app;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
SQL
unset APP_DB_PASSWORD
