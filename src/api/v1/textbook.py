import os
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from rag import delete_textbook_points
from src.crud.textbook import (
    create_textbook_record,
    delete_textbook_by_id,
    get_textbook_by_id,
    get_textbook_by_title,
    get_textbooks,
)
from src.db.session import get_session
from src.schema.textbook import TextBookCreate, TextBookResponse

router = APIRouter(prefix="/textbooks", tags=["Textbooks"])


# ==============================================================================
# Admin Key Verification Dependency
# ==============================================================================


def verify_admin_key(
    x_admin_key: str | None = Header(
        None,
        alias="X-Admin-Key",
        description="Admin secret key required for write operations",
    ),
) -> None:
    """
    Protects administrative write operations (POST, DELETE).
    If ADMIN_API_KEY is configured in the environment (.env), incoming requests
    must supply a matching X-Admin-Key header.
    If ADMIN_API_KEY is not set, write operations are permitted (development mode).
    """
    admin_key = os.getenv("ADMIN_API_KEY")
    if admin_key and x_admin_key != admin_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Admin-Key header.",
        )


# ==============================================================================
# Register a Textbook Record (Metadata Only)
# ==============================================================================


@router.post(
    "/",
    response_model=TextBookResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a textbook metadata record",
    dependencies=[Depends(verify_admin_key)],
)
async def register_textbook(
    payload: TextBookCreate,
    db: AsyncSession = Depends(get_session),
):
    """
    Registers an indexed textbook in the SQL catalog.
    Heavy chunking and vector embedding are performed beforehand by the ingestion script;
    this endpoint records textbook metadata in SQL.
    """
    existing = await get_textbook_by_title(db, title=payload.title)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Textbook '{payload.title}' is already registered in the database.",
        )

    new_book = await create_textbook_record(db=db, textbook_in=payload)
    return new_book


# ==============================================================================
# List All Textbooks
# ==============================================================================


@router.get(
    "/",
    response_model=list[TextBookResponse],
    summary="List all indexed textbooks",
)
async def list_textbooks(
    skip: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(get_session),
):
    """Retrieve all textbooks registered in the catalog."""
    return await get_textbooks(db=db, skip=skip, limit=limit)


# ==============================================================================
# Get Details for a Single Textbook
# ==============================================================================


@router.get(
    "/{textbook_id}",
    response_model=TextBookResponse,
    summary="Get textbook details by ID",
)
async def get_textbook(
    textbook_id: uuid.UUID,
    db: AsyncSession = Depends(get_session),
):
    """Retrieve metadata of a single textbook."""
    book = await get_textbook_by_id(db=db, textbook_id=textbook_id)
    if not book:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Textbook with ID {textbook_id} not found.",
        )
    return book


# ==============================================================================
# Delete a Textbook
# ==============================================================================


@router.delete(
    "/{textbook_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a textbook record and clean up vector index",
    dependencies=[Depends(verify_admin_key)],
)
async def delete_textbook(
    textbook_id: uuid.UUID,
    db: AsyncSession = Depends(get_session),
):
    """
    Deletes a textbook record from SQL and cleans up associated vector points from Qdrant.
    """
    book = await get_textbook_by_id(db=db, textbook_id=textbook_id)
    if not book:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Textbook with ID {textbook_id} not found.",
        )

    # 1. Delete SQL database row
    await delete_textbook_by_id(db=db, textbook_id=textbook_id)

    # 2. Delete corresponding vector points in Qdrant by textbook title
    delete_textbook_points(title=book.title)

    return Response(status_code=status.HTTP_204_NO_CONTENT)
