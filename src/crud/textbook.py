import uuid
from collections.abc import Sequence

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import TextBook
from src.schema.textbook import TextBookCreate


async def create_textbook_record(
    db: AsyncSession, textbook_in: TextBookCreate
) -> TextBook:
    """Inserts a new textbook record into the SQL database."""
    new_textbook = TextBook(**textbook_in.model_dump())
    db.add(new_textbook)
    await db.commit()
    await db.refresh(new_textbook)
    return new_textbook


async def get_textbooks(
    db: AsyncSession,
    skip: int = 0,
    limit: int = 100,
) -> Sequence[TextBook]:
    """Retrieve the textbooks currently eligible for chat retrieval."""
    stmt = eligible_books().order_by(TextBook.title).offset(skip).limit(limit)
    result = await db.execute(stmt)
    return result.scalars().all()


async def get_textbook_by_id(
    db: AsyncSession,
    textbook_id: uuid.UUID,
) -> TextBook | None:
    """Retrieve a single textbook by its unique UUID."""
    stmt = select(TextBook).where(TextBook.textbook_id == textbook_id)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def get_textbook_by_title(
    db: AsyncSession,
    title: str,
) -> TextBook | None:
    """Retrieve a textbook by its title."""
    stmt = select(TextBook).where(TextBook.title == title)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def delete_textbook_by_id(db: AsyncSession, textbook_id: uuid.UUID) -> None:
    stmt = delete(TextBook).where(TextBook.textbook_id == textbook_id)
    await db.execute(stmt)
    await db.commit()


def eligible_books():
    return select(TextBook).where(
        TextBook.deleting.is_(False),
        TextBook.active_revision.is_not(None) | TextBook.legacy_catalog.is_(True),
    )


async def get_search_books(
    db: AsyncSession, *, grade: int | None, subject: str | None, title: str | None,
    textbook_id: uuid.UUID | None = None,
) -> Sequence[TextBook]:
    stmt = eligible_books()
    for column, value in (
        (TextBook.grade, grade), (TextBook.subject, subject), (TextBook.title, title),
        (TextBook.textbook_id, textbook_id),
    ):
        if value is not None:
            stmt = stmt.where(column == value)
    return (await db.scalars(stmt)).all()


async def get_ready_revisions(db: AsyncSession, **filters) -> list[str]:
    books = await get_search_books(db, **filters)
    return [str(book.active_revision) for book in books if book.active_revision]
