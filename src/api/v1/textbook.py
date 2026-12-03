import hmac
import logging
import os
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from rag.vector_store import delete_textbook_points, indexed_revision_count
from src.crud.textbook import (
    delete_textbook_by_id,
    get_textbook_by_id,
    get_textbook_by_title,
    get_textbooks,
)
from src.db.models import TextBook
from src.db.session import get_session
from src.schema.textbook import TextBookCreate, TextBookIndexResponse, TextBookPublish, TextBookResponse

router = APIRouter(prefix="/textbooks", tags=["Textbooks"])
logger = logging.getLogger(__name__)


def verify_admin_key(x_admin_key: str | None = Header(None, alias="X-Admin-Key")):
    admin_key = os.getenv("ADMIN_API_KEY")
    if not admin_key or not admin_key.strip():
        raise HTTPException(503, "Textbook administration is not configured.")
    if not x_admin_key or not hmac.compare_digest(admin_key.encode(), x_admin_key.encode()):
        raise HTTPException(401, "Invalid or missing X-Admin-Key header.")


@router.post("/", response_model=TextBookIndexResponse, status_code=201, dependencies=[Depends(verify_admin_key)])
async def begin_indexing(payload: TextBookCreate, db: AsyncSession = Depends(get_session)):
    """Reserve a new revision while the previously published one stays searchable."""
    revision = uuid.uuid4()
    metadata = payload.model_dump(exclude={"source_document"})
    book = None
    if payload.source_document is not None:
        book = await db.scalar(select(TextBook).where(TextBook.source_document == payload.source_document))
    if book is None:
        book = await get_textbook_by_title(db, payload.title)
        if book is not None and payload.source_document is not None and book.source_document not in (
            None, payload.source_document,
        ):
            raise HTTPException(409, "This title belongs to a different source document.")

    if book is None:
        book = TextBook(
            **metadata, source_document=payload.source_document,
            pending_revision=revision, pending_metadata=metadata,
        )
        db.add(book)
    else:
        stmt = update(TextBook).where(
            TextBook.textbook_id == book.textbook_id, TextBook.deleting.is_(False),
        )
        if payload.source_document is not None:
            stmt = stmt.where(
                TextBook.source_document.is_(None) | (TextBook.source_document == payload.source_document)
            )
        stmt = stmt.values(
            pending_revision=revision, pending_metadata=metadata,
            source_document=payload.source_document or book.source_document,
        ).returning(TextBook)
        try:
            book = await db.scalar(stmt)
        except IntegrityError as exc:
            await db.rollback()
            raise HTTPException(409, "Another request reserved this source document. Retry.") from exc
        if book is None:
            raise HTTPException(409, "The textbook changed or deletion is in progress. Retry.")
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(409, "Another request reserved this textbook. Retry.") from exc
    return book


@router.put("/{textbook_id}/revision", response_model=TextBookResponse, dependencies=[Depends(verify_admin_key)])
async def publish_index(
    textbook_id: uuid.UUID, payload: TextBookPublish, db: AsyncSession = Depends(get_session),
):
    book = await get_textbook_by_id(db, textbook_id)
    if book is None:
        raise HTTPException(404, "Textbook not found.")
    if book.deleting or payload.revision not in (book.pending_revision, book.active_revision):
        raise HTTPException(409, "This revision is no longer pending.")
    if payload.revision == book.active_revision:
        return book
    await db.rollback()
    try:
        count = await run_in_threadpool(indexed_revision_count, str(textbook_id), str(payload.revision))
    except Exception as exc:
        logger.exception("Could not verify indexed textbook revision")
        raise HTTPException(503, "The index could not be checked. Retry publication.") from exc
    if count != payload.chunk_count:
        raise HTTPException(409, "The index does not contain all expected chunks.")

    # Read the previous revision while locking the row, so concurrent operations
    # cannot publish an older upload or clean up the revision currently in use.
    locked = await db.scalar(
        update(TextBook).where(
            TextBook.textbook_id == textbook_id, TextBook.deleting.is_(False),
            TextBook.pending_revision == payload.revision,
        ).values(pending_revision=TextBook.pending_revision).returning(TextBook)
    )
    if locked is None:
        existing = await get_textbook_by_id(db, textbook_id)
        if existing is not None and not existing.deleting and existing.active_revision == payload.revision:
            return existing
        raise HTTPException(409, "This revision is no longer pending.")

    previous = locked.active_revision
    for field, value in (locked.pending_metadata or {}).items():
        setattr(locked, field, value)
    locked.legacy_catalog = False
    locked.active_revision = payload.revision
    locked.pending_revision = None
    locked.pending_metadata = None
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(409, "The revised title belongs to another textbook.") from exc
    if previous is not None:
        try:
            await run_in_threadpool(delete_textbook_points, textbook_id=str(textbook_id), revision=str(previous))
        except Exception:
            logger.exception("Inactive revision %s could not be removed", previous)
    return locked


@router.delete(
    "/{textbook_id}/revisions/{revision}", status_code=204,
    dependencies=[Depends(verify_admin_key)],
)
async def discard_revision(
    textbook_id: uuid.UUID, revision: uuid.UUID, db: AsyncSession = Depends(get_session),
):
    """Abandon a failed upload without risking the published revision."""
    result = await db.execute(
        update(TextBook).where(
            TextBook.textbook_id == textbook_id,
            TextBook.pending_revision == revision,
        ).values(pending_revision=None, pending_metadata=None)
    )
    if not result.rowcount:
        book = await get_textbook_by_id(db, textbook_id)
        if book is not None and book.active_revision == revision:
            raise HTTPException(409, "The revision is already published.")
    await db.commit()
    try:
        await run_in_threadpool(
            delete_textbook_points, textbook_id=str(textbook_id), revision=str(revision),
        )
    except Exception as exc:
        logger.exception("Could not remove abandoned textbook revision %s", revision)
        raise HTTPException(503, "Revision hidden. Retry cleanup.") from exc
    return Response(status_code=204)


@router.get("/", response_model=list[TextBookResponse])
async def list_textbooks(
    skip: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500),
    db: AsyncSession = Depends(get_session),
):
    return await get_textbooks(db=db, skip=skip, limit=limit)


@router.get("/{textbook_id}", response_model=TextBookResponse)
async def get_textbook(textbook_id: uuid.UUID, db: AsyncSession = Depends(get_session)):
    book = await get_textbook_by_id(db, textbook_id)
    if book is None or book.deleting or (book.active_revision is None and not book.legacy_catalog):
        raise HTTPException(404, "Textbook not found.")
    return book


@router.delete("/{textbook_id}", status_code=204, dependencies=[Depends(verify_admin_key)])
async def delete_textbook(textbook_id: uuid.UUID, db: AsyncSession = Depends(get_session)):
    stmt = update(TextBook).where(TextBook.textbook_id == textbook_id).values(
        deleting=True, pending_revision=None, pending_metadata=None,
    ).returning(TextBook)
    book = await db.scalar(stmt)
    if book is None:
        raise HTTPException(404, "Textbook not found.")
    await db.commit()
    try:
        await run_in_threadpool(delete_textbook_points, title=book.title, textbook_id=str(textbook_id))
    except Exception as exc:
        logger.exception("Could not delete textbook %s from Qdrant", textbook_id)
        raise HTTPException(503, "Textbook hidden. Retry deletion to finish removing it.") from exc
    await delete_textbook_by_id(db, textbook_id)
    return Response(status_code=204)
