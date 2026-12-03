import enum
import uuid
from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, false
from sqlalchemy import Uuid as UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .session import Base

local_tz = datetime.now().astimezone().tzinfo


class MessageRole(str, enum.Enum):
    USER = "user"
    AGENT = "agent"


class UserRole(str, enum.Enum):
    ADMIN = "admin"
    STUDENT = "student"


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    role: Mapped[UserRole] = mapped_column(nullable=False)
    user_name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(local_tz)
    )


class AuthSession(Base):
    __tablename__ = "auth_sessions"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE"), index=True
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class TextBook(Base):
    __tablename__ = "textbooks"

    textbook_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    source_document: Mapped[str | None] = mapped_column(String(255), unique=True)
    pending_metadata: Mapped[dict | None] = mapped_column(JSON)
    legacy_catalog: Mapped[bool] = mapped_column(default=False, server_default=false())
    active_revision: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    pending_revision: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    deleting: Mapped[bool] = mapped_column(default=False, server_default=false())
    title: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    grade: Mapped[int | None] = mapped_column(Integer, nullable=True)
    subject: Mapped[str | None] = mapped_column(String(100), nullable=True)
    medium: Mapped[str] = mapped_column(String(50), default="english")
    edition: Mapped[str | None] = mapped_column(String(50), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(local_tz)
    )


class Chats(Base):
    __tablename__ = "chats"

    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    owner_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.user_id"), index=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    textbook_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    textbook_title: Mapped[str | None] = mapped_column(String(255))
    conversation_summary: Mapped[str | None] = mapped_column(Text)
    summarized_messages: Mapped[int] = mapped_column(default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(local_tz)
    )

    # relationship
    messages: Mapped[list["Messages"]] = relationship(
        back_populates="chat",
        cascade="all, delete-orphan",
        order_by="(Messages.created_at, Messages.message_id)",
    )


class Messages(Base):
    __tablename__ = "messages"
    __table_args__ = (UniqueConstraint("chat_id", "request_id", "role"),)

    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chats.chat_id", ondelete="CASCADE"), index=True
    )
    textbook_title: Mapped[str | None] = mapped_column(String(255))
    request_fingerprint: Mapped[str | None] = mapped_column(String(64))
    request_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    role: Mapped[MessageRole] = mapped_column(nullable=False)
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    citations: Mapped[list[dict] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(local_tz)
    )

    # relationship
    chat: Mapped["Chats"] = relationship(back_populates="messages")
