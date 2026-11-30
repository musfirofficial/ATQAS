from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.db.models import MessageRole


class MessageCreate(BaseModel):
    content: str = Field(..., min_length=1, description="Student query or message")
    stream: bool = Field(
        default=False,
        description="Whether to stream response tokens via Server-Sent Events (SSE)",
    )
    grade: int | None = Field(default=None, description="Optional textbook grade filter")
    subject: str | None = Field(default=None, description="Optional subject filter")
    title: str | None = Field(default=None, description="Optional textbook title filter")


class MessageResponse(BaseModel):
    message_id: UUID
    chat_id: UUID
    role: MessageRole
    content: str | None = None
    citations: list[dict[str, Any]] | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatCreate(BaseModel):
    summary: str | None = Field(
        default=None, description="Optional topic or summary for the chat session"
    )


class ChatResponse(BaseModel):
    chat_id: UUID
    summary: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatDetailResponse(ChatResponse):
    messages: list[MessageResponse] = []
