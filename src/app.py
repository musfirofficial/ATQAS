from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.v1 import chat_router, textbook_router
from src.api.v1.auth import router as auth_router
from src.db.session import engine, init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize database tables on startup
    await init_db()
    yield
    # Dispose engine connections on shutdown
    await engine.dispose()


app = FastAPI(
    title="ATQAS API",
    description="Academic RAG system for intelligent textbook learning.",
    version="0.1.0",
    lifespan=lifespan,
)

# The browser uses bearer tokens, so cross-origin cookies are unnecessary.
cors_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip().rstrip("/") for origin in cors_origins.split(",") if origin.strip()],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Admin-Key"],
)

# Register API v1 Routers
app.include_router(auth_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(textbook_router, prefix="/api/v1")



@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy", "service": "ATQAS API"}
