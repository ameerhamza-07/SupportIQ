"""Explicit development-only bootstrap; never drops or migrates tables."""
from sqlalchemy import inspect, text

from backend.database.models import Base
from backend.database.session import get_engine


def initialize_database():
    engine = get_engine()
    if engine.url.database != "supportiq":
        raise ValueError("Bootstrap requires the dedicated supportiq database.")
    expected = set(Base.metadata.tables)
    with engine.begin() as connection:
        name, role, superuser = connection.execute(text(
            "SELECT current_database(), current_user, current_setting('is_superuser')"
        )).one()
        if name != "supportiq" or role != engine.url.username or superuser != "off":
            raise RuntimeError("Use the dedicated database and non-superuser application role.")
        existing = set(inspect(connection).get_table_names()) & expected
        if existing and existing != expected:
            raise RuntimeError("Partial schema exists; investigate before bootstrapping.")
        if not existing:
            Base.metadata.create_all(connection)
        inspector = inspect(connection)
        for table in Base.metadata.sorted_tables:
            actual = {col["name"] for col in inspector.get_columns(table.name)}
            if actual != set(table.columns.keys()):
                raise RuntimeError(f"Schema differs for {table.name}; use a migration.")
    # Do not print the URL, user password, or database rows.
    return sorted(expected)


if __name__ == "__main__":
    try:
        tables = initialize_database()
    except Exception:
        # Connection errors can contain environment-specific information.
        raise SystemExit("Database initialization failed. Check local server, credentials, "
                         "database name and schema.") from None
    print("PostgreSQL connection and schema bootstrap passed.")
    print("Tables:", ", ".join(tables))
