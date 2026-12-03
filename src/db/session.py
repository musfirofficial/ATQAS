import os
import re
from collections.abc import AsyncGenerator
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import event, inspect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.schema import CreateTable

ROOT_DIR = Path(__file__).resolve().parents[2]

# 1. Load environment variables from .env file


load_dotenv(ROOT_DIR / ".env")

DEFAULT_DB_PATH = ROOT_DIR / "data" / "ATQAS.db"
if not os.getenv("DATABASE_URL"):
    DEFAULT_DB_PATH.parent.mkdir(exist_ok=True)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite+aiosqlite:///{DEFAULT_DB_PATH}")

# Normalize PostgreSQL URLs for asyncpg (e.g. Neon, Supabase, Render)
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+asyncpg://", 1)
elif DATABASE_URL.startswith("postgresql://") and not DATABASE_URL.startswith("postgresql+"):
    DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1)

# asyncpg expects 'ssl=require' instead of libpq's 'sslmode=require'
if "sslmode=" in DATABASE_URL:
    DATABASE_URL = DATABASE_URL.replace("sslmode=require", "ssl=require").replace(
        "sslmode=verify-full", "ssl=require"
    ).replace("sslmode=prefer", "ssl=prefer")

# asyncpg does not support 'channel_binding', strip it if present
if "channel_binding=" in DATABASE_URL:
    DATABASE_URL = re.sub(r"([?&])channel_binding=[^&]+(&|$)", r"\1", DATABASE_URL)
    DATABASE_URL = re.sub(r"[?&]$", "", DATABASE_URL)

SQL_ECHO = os.getenv("SQL_ECHO", "false").lower() in ("true", "1", "yes")

# 2. Create an asynchronous engine
# statement_cache_size=0 ensures compatibility with Neon / PgBouncer connection poolers
connect_args = (
    {"check_same_thread": False}
    if "sqlite" in DATABASE_URL
    else {"statement_cache_size": 0}
)
engine = create_async_engine(
    DATABASE_URL,
    echo=SQL_ECHO,
    connect_args=connect_args,
)

if engine.dialect.name == "sqlite":
    @event.listens_for(engine.sync_engine, "connect")
    def enable_foreign_keys(connection, _record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


# 3. Create an asynchronous session maker
async_session = async_sessionmaker(
    bind=engine, class_=AsyncSession, expire_on_commit=False
)


# 4. Define a base class for declarative models
class Base(DeclarativeBase):
    pass


# 5. Create a function to get an asynchronous session
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with async_session() as session:
        yield session


# 6. Create a function to initialize the database
async def init_db():
    """Create missing tables and upgrade existing ones before serving requests."""
    from . import models  # noqa: F401 - Ensure models are registered in Base.metadata

    async with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            await conn.exec_driver_sql("SELECT pg_advisory_xact_lock(724031927)")
        elif conn.dialect.name == "sqlite":
            await conn.exec_driver_sql("BEGIN IMMEDIATE")
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(upgrade_existing_tables)


def upgrade_existing_tables(connection):
    """Apply additive changes to databases created before chat ownership and book revisions."""
    uuid_type = Base.metadata.tables["chats"].c.chat_id.type.compile(
        dialect=connection.dialect
    )
    additions = {
        "chats": {
            "owner_id": f"{uuid_type} REFERENCES users(user_id)",
            "textbook_id": str(uuid_type),
            "textbook_title": "VARCHAR(255)",
            "conversation_summary": "TEXT",
            "summarized_messages": "INTEGER NOT NULL DEFAULT 0",
        },
        "messages": {
            "request_id": str(uuid_type),
            "request_fingerprint": "VARCHAR(64)",
            "textbook_title": "VARCHAR(255)",
        },
        "textbooks": {
            "source_document": "VARCHAR(255)",
            "pending_metadata": "JSON",
            "legacy_catalog": "BOOLEAN NOT NULL DEFAULT FALSE",
            "active_revision": str(uuid_type),
            "pending_revision": str(uuid_type),
            "deleting": "BOOLEAN NOT NULL DEFAULT FALSE",
        },
    }
    inspector = inspect(connection)
    for table, columns in additions.items():
        existing = {column["name"] for column in inspector.get_columns(table)}
        for column, definition in columns.items():
            if column not in existing:
                connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        if table == "textbooks" and "legacy_catalog" not in existing:
            connection.exec_driver_sql(
                "UPDATE textbooks SET legacy_catalog = TRUE WHERE active_revision IS NULL "
                "AND pending_revision IS NULL AND source_document IS NULL AND NOT deleting"
            )
    connection.exec_driver_sql(
        "CREATE INDEX IF NOT EXISTS ix_chats_owner_id ON chats (owner_id)"
    )
    if not any(
        item["column_names"] == ["source_document"]
        for item in inspector.get_unique_constraints("textbooks")
    ):
        connection.exec_driver_sql(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_textbooks_source_document ON textbooks (source_document)"
        )
    upgrade_chat_delete_cascade(connection)
    if not any(
        item["column_names"] == ["chat_id", "request_id", "role"]
        for item in inspector.get_unique_constraints("messages")
    ):
        connection.exec_driver_sql(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_messages_request "
            "ON messages (chat_id, request_id, role)"
        )


def upgrade_chat_delete_cascade(connection):
    foreign_keys = inspect(connection).get_foreign_keys("messages")
    chat_key = next((key for key in foreign_keys if key["constrained_columns"] == ["chat_id"]), None)
    if chat_key and chat_key["options"].get("ondelete") == "CASCADE":
        return

    if connection.dialect.name == "postgresql":
        if chat_key:
            name = connection.dialect.identifier_preparer.quote(chat_key["name"])
            connection.exec_driver_sql(f"ALTER TABLE messages DROP CONSTRAINT {name}")
        connection.exec_driver_sql(
            "ALTER TABLE messages ADD CONSTRAINT messages_chat_id_fkey "
            "FOREIGN KEY (chat_id) REFERENCES chats(chat_id) ON DELETE CASCADE NOT VALID"
        )
    elif connection.dialect.name == "sqlite":
        has_parent = "EXISTS (SELECT 1 FROM chats WHERE chats.chat_id = messages.chat_id)"
        orphans = connection.exec_driver_sql(
            f"SELECT 1 FROM messages WHERE NOT {has_parent} LIMIT 1"
        ).first()
        table = Base.metadata.tables["messages"]
        columns = ", ".join(column.name for column in table.columns)
        if orphans:
            # Preserve the original records for recovery while removing them from chat storage.
            connection.exec_driver_sql(
                f"CREATE TABLE IF NOT EXISTS orphaned_messages AS SELECT {columns} "
                "FROM messages WHERE 1 = 0"
            )
            connection.exec_driver_sql(
                f"INSERT INTO orphaned_messages ({columns}) SELECT {columns} "
                f"FROM messages WHERE NOT {has_parent}"
            )

        ddl = str(CreateTable(table).compile(dialect=connection.dialect))
        connection.exec_driver_sql(ddl.replace("CREATE TABLE messages", "CREATE TABLE messages_upgrade", 1))
        connection.exec_driver_sql(
            f"INSERT INTO messages_upgrade ({columns}) SELECT {columns} "
            f"FROM messages WHERE {has_parent}"
        )
        connection.exec_driver_sql("DROP TABLE messages")
        connection.exec_driver_sql("ALTER TABLE messages_upgrade RENAME TO messages")
        for index in table.indexes:
            index.create(connection)
