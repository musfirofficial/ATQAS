import uuid
from collections.abc import Sequence

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.db.models import Chats, MessageRole, Messages


async def create_chat(
    db: AsyncSession,
    summary: str | None = None,
) -> Chats:
    """Creates and persists a new chat session."""
    chat = Chats(summary=summary)
    db.add(chat)
    await db.commit()
    await db.refresh(chat)
    return chat


async def get_chats(
    db: AsyncSession,
    skip: int = 0,
    limit: int = 50,
) -> Sequence[Chats]:
    """Retrieves chat sessions ordered by newest first."""
    stmt = select(Chats).order_by(Chats.created_at.desc()).offset(skip).limit(limit)
    result = await db.execute(stmt)
    return result.scalars().all()


async def get_chat_by_id(
    db: AsyncSession,
    chat_id: uuid.UUID,
) -> Chats | None:
    """Retrieves a single chat session with its full message history."""
    stmt = (
        select(Chats)
        .where(Chats.chat_id == chat_id)
        .options(selectinload(Chats.messages))
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def delete_chat_by_id(
    db: AsyncSession,
    chat_id: uuid.UUID,
) -> bool:
    """Deletes a chat session (messages are deleted via cascade)."""
    stmt = delete(Chats).where(Chats.chat_id == chat_id)
    result = await db.execute(stmt)
    await db.commit()
    return result.rowcount > 0


async def create_message(
    db: AsyncSession,
    chat_id: uuid.UUID,
    role: MessageRole,
    content: str,
    citations: list[dict] | None = None,
) -> Messages:
    """Appends a new message (user prompt or agent answer + citations) to a chat session."""
    msg = Messages(
        chat_id=chat_id,
        role=role,
        content=content,
        citations=citations,
    )
    db.add(msg)
    await db.commit()
    await db.refresh(msg)
    return msg


async def update_chat_summary(
    db: AsyncSession,
    chat_id: uuid.UUID,
    summary: str,
) -> None:
    """Updates the summary/title of a chat session."""
    stmt = update(Chats).where(Chats.chat_id == chat_id).values(summary=summary)
    await db.execute(stmt)
    await db.commit()
