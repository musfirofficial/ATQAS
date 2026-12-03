from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.db.models import MessageRole


class MessageCreate(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000, description="Student query or message")
    request_id: UUID | None = Field(default=None, description="Reuse this ID when retrying a turn")
    stream: bool = Field(
        default=False,
        description="Whether to stream response tokens via Server-Sent Events (SSE)",
    )
    textbook_id: UUID | None = None
    grade: int | None = Field(default=None, description="Optional textbook grade filter")
    subject: str | None = Field(default=None, description="Optional subject filter")
    title: str | None = Field(default=None, description="Optional textbook title filter")


class MessageResponse(BaseModel):
    message_id: UUID
    chat_id: UUID
    role: MessageRole
    content: str | None = None
    textbook_title: str | None = None
    citations: list[dict[str, Any]] | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatCreate(BaseModel):
    textbook_id: UUID | None = None
    summary: str | None = Field(
        default=None, max_length=255, description="Optional topic or summary for the chat session"
    )


class ChatResponse(BaseModel):
    textbook_id: UUID | None = None
    textbook_title: str | None = None
    chat_id: UUID
    summary: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatDetailResponse(ChatResponse):
    messages: list[MessageResponse] = Field(default_factory=list)
