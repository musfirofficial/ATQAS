import os
import re
from collections.abc import AsyncGenerator

from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from rag.core.config import ROOT_DIR

# 1. Load environment variables from .env file


load_dotenv(ROOT_DIR / ".env")

DEFAULT_DB_PATH = ROOT_DIR / "data" / "ATQAS.db"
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
    """Creates all database tables defined in Base models if they don't exist."""
    from . import models  # noqa: F401 - Ensure models are registered in Base.metadata

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
