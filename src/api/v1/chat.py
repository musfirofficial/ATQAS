import hashlib
import json
import logging
import uuid

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from rag.condense import condense_history, update_summary
from rag.engine import EmptyTextbookIndexError, cited_sources, query
from src.api.v1.auth import current_user_id
from src.crud.chat import (
    create_chat,
    delete_chat_by_id,
    get_chat_by_id,
    get_chats,
    get_history,
    get_request_messages,
    save_turn,
)
from src.crud.textbook import get_search_books, get_textbook_by_id
from src.db.models import MessageRole
from src.db.session import async_session, get_session
from src.schema.chat import ChatCreate, ChatDetailResponse, ChatResponse, MessageCreate, MessageResponse

router = APIRouter(prefix="/chats", tags=["Chat & RAG"])
logger = logging.getLogger(__name__)


@router.post("/", response_model=ChatResponse, status_code=201)
async def create_chat_session(
    payload: ChatCreate | None = None,
    owner_id: uuid.UUID = Depends(current_user_id),
    db: AsyncSession = Depends(get_session),
):
    textbook = await require_published_textbook(db, payload.textbook_id) if payload and payload.textbook_id else None
    return await create_chat(db, owner_id, payload.summary if payload else None, textbook)


async def require_published_textbook(db: AsyncSession, textbook_id: uuid.UUID):
    textbook = await get_textbook_by_id(db, textbook_id)
    if textbook is None or textbook.deleting or (textbook.active_revision is None and not textbook.legacy_catalog):
        raise HTTPException(404, "This textbook is no longer available.")
    return textbook


@router.get("/", response_model=list[ChatResponse])
async def list_chat_sessions(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    owner_id: uuid.UUID = Depends(current_user_id),
    db: AsyncSession = Depends(get_session),
):
    return await get_chats(db, owner_id, skip, limit)


@router.get("/{chat_id}", response_model=ChatDetailResponse)
async def get_chat_session(
    chat_id: uuid.UUID,
    owner_id: uuid.UUID = Depends(current_user_id),
    db: AsyncSession = Depends(get_session),
):
    chat = await get_chat_by_id(db, chat_id, owner_id, with_messages=True)
    if chat is None:
        raise HTTPException(404, "Chat session not found.")
    return chat


@router.delete("/{chat_id}", status_code=204)
async def delete_chat_session(
    chat_id: uuid.UUID,
    owner_id: uuid.UUID = Depends(current_user_id),
    db: AsyncSession = Depends(get_session),
):
    if not await delete_chat_by_id(db, chat_id, owner_id):
        raise HTTPException(404, "Chat session not found.")


def event(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


def stream_response(events):
    return StreamingResponse(events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/{chat_id}/messages", response_model=MessageResponse)
async def send_message(
    chat_id: uuid.UUID,
    payload: MessageCreate,
    owner_id: uuid.UUID = Depends(current_user_id),
    db: AsyncSession = Depends(get_session),
):
    chat = await get_chat_by_id(db, chat_id, owner_id)
    if chat is None:
        raise HTTPException(404, "Chat session not found.")
    request_id = payload.request_id or uuid.uuid4()
    fields = payload.model_dump(mode="json", exclude={"request_id", "stream"})
    if payload.textbook_id is None:
        fields.pop("textbook_id")
    fingerprint = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    previous = await get_request_messages(db, chat_id, request_id)
    if previous:
        agent = previous.get(MessageRole.AGENT)
        question = previous.get(MessageRole.USER)
        if agent is None or question is None or question.request_fingerprint != fingerprint:
            raise HTTPException(409, "This request ID was already used.")
        saved = MessageResponse.model_validate(agent)
        if not payload.stream:
            return saved

        async def replay():
            yield event({"source_labels": saved.citations or []})
            yield event({"token": saved.content or ""})
            yield event({"citations": saved.citations or [], "message_id": str(saved.message_id)})
            yield "data: [DONE]\n\n"

        return stream_response(replay())

    summary = chat.conversation_summary or ""
    summarized = chat.summarized_messages
    recent, older = await get_history(db, chat_id, summarized)
    if chat.textbook_id and payload.textbook_id and payload.textbook_id != chat.textbook_id:
        raise HTTPException(409, "This chat is tied to a different textbook.")
    textbook_id = chat.textbook_id or payload.textbook_id
    textbook = await require_published_textbook(db, textbook_id) if textbook_id else None
    mentioned_title = textbook.title if textbook and chat.textbook_id is None else None
    books = await get_search_books(
        db, grade=payload.grade, subject=payload.subject, title=payload.title,
        textbook_id=textbook_id,
    )
    revisions = [str(book.active_revision) for book in books if book.active_revision]
    legacy_titles = [book.title for book in books if book.legacy_catalog and not book.active_revision]
    await db.rollback()
    if not revisions and not legacy_titles:
        raise HTTPException(409, "No searchable textbook in the catalog matches this request.")

    async def prepare(stream: bool):
        updated = await run_in_threadpool(update_summary, older, summary) if older else None
        condensed = await run_in_threadpool(condense_history, payload.content, recent, updated or summary)
        result, citations = await run_in_threadpool(
            query, question=condensed, stream=stream, active_revisions=revisions, legacy_titles=legacy_titles,
        )
        return result, citations, updated

    async def persist(answer, citations, updated):
        async with async_session() as session:
            agent, inserted = await save_turn(
                session, chat_id, owner_id, request_id, payload.content, fingerprint, answer, citations,
                summarized, updated or summary, summarized + (len(older) if updated is not None else 0),
                textbook_title=mentioned_title,
            )
            if agent is None:
                raise HTTPException(404, "Chat session not found.")
            if not inserted:
                previous = await get_request_messages(session, chat_id, request_id)
                if previous[MessageRole.USER].request_fingerprint != fingerprint:
                    raise HTTPException(409, "This request ID was already used.")
            return MessageResponse.model_validate(agent), inserted

    if payload.stream:
        async def events():
            tokens = None
            try:
                tokens, sources, updated = await prepare(stream=True)
                yield event({"source_labels": sources})
                text = []
                while (token := await run_in_threadpool(next, tokens, None)) is not None:
                    text.append(token)
                    yield event({"token": token})
                answer = "".join(text)
                if not answer:
                    raise ValueError("The answer stream returned no content.")
                saved, inserted = await persist(answer, cited_sources(answer, sources), updated)
                if not inserted:
                    yield event({"error": "Request already completed. Retry to replay the saved answer."})
                    return
                yield event({"citations": saved.citations, "message_id": str(saved.message_id)})
                yield "data: [DONE]\n\n"
            except EmptyTextbookIndexError as exc:
                yield event({"error": str(exc)})
            except HTTPException as exc:
                yield event({"error": exc.detail})
            except Exception:
                logger.exception("Streaming chat turn failed")
                yield event({"error": "The answer could not be completed and saved."})
            finally:
                if hasattr(tokens, "close"):
                    with anyio.CancelScope(shield=True):
                        await run_in_threadpool(tokens.close)

        return stream_response(events())

    try:
        answer, sources, updated = await prepare(stream=False)
        saved, _ = await persist(answer, sources, updated)
        return saved
    except EmptyTextbookIndexError as exc:
        raise HTTPException(503, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Chat turn failed")
        raise HTTPException(503, "The answer could not be completed and saved.") from exc
