import json
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from rag.condense import condense_history
from rag.engine import query
from src.crud.chat import (
    create_chat,
    create_message,
    delete_chat_by_id,
    get_chat_by_id,
    get_chats,
    update_chat_summary,
)
from src.db.models import MessageRole
from src.db.session import async_session, get_session
from src.schema.chat import (
    ChatCreate,
    ChatDetailResponse,
    ChatResponse,
    MessageCreate,
    MessageResponse,
)

router = APIRouter(prefix="/chats", tags=["Chat & RAG"])


# ==============================================================================
# Chat Session Management
# ==============================================================================


@router.post(
    "/",
    response_model=ChatResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new chat session",
)
async def create_chat_session(
    payload: ChatCreate | None = None,
    db: AsyncSession = Depends(get_session),
):
    """Initializes a new empty chat session."""
    summary = payload.summary if payload else None
    return await create_chat(db=db, summary=summary)


@router.get(
    "/",
    response_model=list[ChatResponse],
    summary="List all chat sessions",
)
async def list_chat_sessions(
    skip: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(get_session),
):
    """Retrieves recent chat sessions ordered by newest first."""
    return await get_chats(db=db, skip=skip, limit=limit)


@router.get(
    "/{chat_id}",
    response_model=ChatDetailResponse,
    summary="Get chat session details and message history",
)
async def get_chat_session(
    chat_id: uuid.UUID,
    db: AsyncSession = Depends(get_session),
):
    """Fetches a chat session with its full message history and citations."""
    chat = await get_chat_by_id(db=db, chat_id=chat_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session '{chat_id}' not found.",
        )
    return chat


@router.delete(
    "/{chat_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a chat session",
)
async def delete_chat_session(
    chat_id: uuid.UUID,
    db: AsyncSession = Depends(get_session),
):
    """Deletes a chat session and all of its associated messages."""
    chat = await get_chat_by_id(db=db, chat_id=chat_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session '{chat_id}' not found.",
        )
    await delete_chat_by_id(db=db, chat_id=chat_id)


# ==============================================================================
# Send Message & RAG Query
# ==============================================================================


@router.post(
    "/{chat_id}/messages",
    response_model=MessageResponse,
    summary="Send a message and get a textbook-grounded answer",
)
async def send_message(
    chat_id: uuid.UUID,
    payload: MessageCreate,
    db: AsyncSession = Depends(get_session),
):
    """
    Submits a student question to the RAG engine:
    1. Records the user's message in the database.
    2. Rewrites follow-up questions using conversation history into a standalone query.
    3. Retrieves grounded context chunks via hybrid search (Dense + BM25).
    4. Generates an academic response via Groq with citations.
    5. Returns either a JSON MessageResponse or a live SSE token stream.
    """
    chat = await get_chat_by_id(db=db, chat_id=chat_id)
    if not chat:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session '{chat_id}' not found.",
        )

    # 1. Save user's question to the database
    await create_message(
        db=db,
        chat_id=chat_id,
        role=MessageRole.USER,
        content=payload.content,
    )

    # 2. Build history and condense follow-up queries
    history_messages = [
        {"role": m.role.value, "content": m.content or ""}
        for m in chat.messages
    ]
    condensed_query = condense_history(
        query=payload.content,
        messages=history_messages,
        summary=chat.summary or "",
    )

    # 3. Build metadata filter conditions
    filters = {}
    if payload.grade is not None:
        filters["grade"] = payload.grade
    if payload.subject:
        filters["subject"] = payload.subject
    if payload.title:
        filters["title"] = payload.title
    filter_conditions = filters if filters else None

    had_summary = bool(chat.summary)

    # 4. Handle Streaming Response (Server-Sent Events)
    if payload.stream:
        token_generator, citations = query(
            question=condensed_query,
            filter_conditions=filter_conditions,
            stream=True,
        )

        async def sse_event_stream() -> AsyncGenerator[str, None]:
            collected_text = []
            for token in token_generator:
                collected_text.append(token)
                data = json.dumps({"token": token})
                yield f"data: {data}\n\n"

            # Emit citations metadata event
            full_answer = "".join(collected_text)
            citations_data = json.dumps({"citations": citations})
            yield f"data: {citations_data}\n\n"
            yield "data: [DONE]\n\n"

            # Persist agent response & citations in SQL using an independent session
            async with async_session() as session:
                await create_message(
                    db=session,
                    chat_id=chat_id,
                    role=MessageRole.AGENT,
                    content=full_answer,
                    citations=citations,
                )
                if not had_summary:
                    snippet = payload.content[:60] + ("..." if len(payload.content) > 60 else "")
                    await update_chat_summary(db=session, chat_id=chat_id, summary=snippet)

        return StreamingResponse(
            sse_event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    # 5. Handle Non-Streaming JSON Response
    answer, citations = query(
        question=condensed_query,
        filter_conditions=filter_conditions,
        stream=False,
    )

    agent_message = await create_message(
        db=db,
        chat_id=chat_id,
        role=MessageRole.AGENT,
        content=answer,
        citations=citations,
    )

    # Auto-set topic summary from first user prompt if unset
    if not had_summary:
        snippet = payload.content[:60] + ("..." if len(payload.content) > 60 else "")
        await update_chat_summary(db=db, chat_id=chat_id, summary=snippet)

    return agent_message
