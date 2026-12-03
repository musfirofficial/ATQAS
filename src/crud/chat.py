import uuid

from sqlalchemy import and_, delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from rag.core.citations import SOURCE_MARKER
from src.db.models import Chats, MessageRole, Messages, TextBook

RECENT_MESSAGES = 8
SUMMARY_BATCH = 12


async def create_chat(
    db: AsyncSession, owner_id: uuid.UUID, summary: str | None, textbook: TextBook | None = None,
) -> Chats:
    chat = Chats(
        owner_id=owner_id, summary=summary,
        textbook_id=textbook.textbook_id if textbook else None,
        textbook_title=textbook.title if textbook else None,
    )
    db.add(chat)
    await db.commit()
    return chat


async def get_chats(db: AsyncSession, owner_id: uuid.UUID, skip: int, limit: int):
    result = await db.scalars(
        select(Chats).where(Chats.owner_id == owner_id)
        .order_by(Chats.created_at.desc(), Chats.chat_id).offset(skip).limit(limit)
    )
    return result.all()


async def get_chat_by_id(
    db: AsyncSession, chat_id: uuid.UUID, owner_id: uuid.UUID, *, with_messages: bool = False
) -> Chats | None:
    stmt = select(Chats).where(Chats.chat_id == chat_id, Chats.owner_id == owner_id)
    if with_messages:
        stmt = stmt.options(selectinload(Chats.messages))
    return await db.scalar(stmt)


async def delete_chat_by_id(db: AsyncSession, chat_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
    # Lock the chat before touching its messages, including on pre-existing schemas.
    if not await lock_chat(db, chat_id, owner_id):
        await db.rollback()
        return False
    await db.execute(delete(Messages).where(Messages.chat_id == chat_id))
    await db.execute(delete(Chats).where(Chats.chat_id == chat_id, Chats.owner_id == owner_id))
    await db.commit()
    return True


async def lock_chat(db: AsyncSession, chat_id: uuid.UUID, owner_id: uuid.UUID) -> bool:
    result = await db.execute(
        update(Chats).where(Chats.chat_id == chat_id, Chats.owner_id == owner_id)
        .values(summarized_messages=Chats.summarized_messages)
    )
    return result.rowcount == 1


async def get_history(db: AsyncSession, chat_id: uuid.UUID, summarized: int):
    recent = (await db.scalars(
        select(Messages).where(Messages.chat_id == chat_id)
        .order_by(Messages.created_at.desc(), Messages.message_id.desc()).limit(RECENT_MESSAGES)
    )).all()
    older = []
    if len(recent) == RECENT_MESSAGES:
        cutoff = recent[-1]
        older = (await db.scalars(
            select(Messages).where(
                Messages.chat_id == chat_id,
                (Messages.created_at < cutoff.created_at) | and_(
                    Messages.created_at == cutoff.created_at,
                    Messages.message_id < cutoff.message_id,
                ),
            ).order_by(Messages.created_at, Messages.message_id)
            .offset(summarized).limit(SUMMARY_BATCH)
        )).all()

    def as_history(rows):
        return [{"role": row.role.value, "content": (SOURCE_MARKER.sub("", row.content or "") if row.role == MessageRole.AGENT else (row.content or ""))[:2400]} for row in rows]

    return as_history(reversed(recent)), as_history(older)


async def get_request_messages(db: AsyncSession, chat_id: uuid.UUID, request_id: uuid.UUID):
    rows = await db.scalars(select(Messages).where(
        Messages.chat_id == chat_id, Messages.request_id == request_id,
    ))
    return {row.role: row for row in rows}


async def save_turn(
    db: AsyncSession, chat_id: uuid.UUID, owner_id: uuid.UUID, request_id: uuid.UUID,
    question: str, request_fingerprint: str, answer: str, citations: list[dict],
    previous_summary_count: int, conversation_summary: str, summary_count: int,
    textbook_title: str | None = None,
) -> tuple[Messages | None, bool]:
    if not await lock_chat(db, chat_id, owner_id):
        await db.rollback()
        return None, False
    existing = await get_request_messages(db, chat_id, request_id)
    if existing:
        await db.commit()
        return existing.get(MessageRole.AGENT), False

    db.add(Messages(
        chat_id=chat_id, request_id=request_id, role=MessageRole.USER,
        content=question, request_fingerprint=request_fingerprint, textbook_title=textbook_title,
    ))
    await db.flush()
    agent = Messages(
        chat_id=chat_id, request_id=request_id, role=MessageRole.AGENT,
        content=answer, citations=citations,
    )
    db.add(agent)
    await db.execute(
        update(Chats).where(Chats.chat_id == chat_id, Chats.summary.is_(None))
        .values(summary=question[:60] + ("..." if len(question) > 60 else ""))
    )
    if summary_count > previous_summary_count:
        await db.execute(
            update(Chats).where(
                Chats.chat_id == chat_id, Chats.summarized_messages == previous_summary_count,
            ).values(conversation_summary=conversation_summary, summarized_messages=summary_count)
        )
    await db.commit()
    return agent, True
