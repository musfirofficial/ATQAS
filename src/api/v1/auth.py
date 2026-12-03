import hashlib
import hmac
import secrets
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import AuthSession, User, UserRole
from src.db.session import get_session

router = APIRouter(prefix="/auth", tags=["Authentication"])
bearer = HTTPBearer(auto_error=False)


class Credentials(BaseModel):
    user_name: str = Field(min_length=3, max_length=80, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


def password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}:{password_digest(password, salt).hex()}"


def verify_password(password: str, stored: str | None) -> bool:
    salt, separator, expected = (stored or "").partition(":")
    if not separator:
        salt, expected = "00" * 16, "00" * 64
    try:
        actual = password_digest(password, bytes.fromhex(salt))
        return hmac.compare_digest(actual, bytes.fromhex(expected)) and bool(separator)
    except ValueError:
        return False


def auth_required() -> HTTPException:
    return HTTPException(401, "Invalid credentials or expired session.", {"WWW-Authenticate": "Bearer"})


async def current_user_id(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: AsyncSession = Depends(get_session),
) -> uuid.UUID:
    if credentials is None or len(credentials.credentials) != 43:
        raise auth_required()
    digest = hashlib.sha256(credentials.credentials.encode()).hexdigest()
    user_id = await db.scalar(
        select(AuthSession.user_id).where(
            AuthSession.token_hash == digest,
            AuthSession.expires_at > datetime.now(UTC),
        )
    )
    if user_id is None:
        raise auth_required()
    return user_id


@router.post("/register", response_model=TokenResponse, status_code=201)
async def register(payload: Credentials, db: AsyncSession = Depends(get_session)):
    password_hash = await run_in_threadpool(hash_password, payload.password)
    user = User(user_name=payload.user_name.lower(), password_hash=password_hash, role=UserRole.STUDENT)
    db.add(user)
    try:
        await db.flush()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(409, "Username already exists.") from exc
    return await issue_session(db, user.user_id)


@router.post("/login", response_model=TokenResponse)
async def login(payload: Credentials, db: AsyncSession = Depends(get_session)):
    user = await db.scalar(select(User).where(User.user_name == payload.user_name.lower()))
    if not await run_in_threadpool(verify_password, payload.password, user.password_hash if user else None):
        raise auth_required()
    return await issue_session(db, user.user_id)


async def issue_session(db: AsyncSession, user_id: uuid.UUID) -> TokenResponse:
    token = secrets.token_urlsafe(32)
    await db.execute(delete(AuthSession).where(AuthSession.expires_at <= datetime.now(UTC)))
    db.add(AuthSession(
        token_hash=hashlib.sha256(token.encode()).hexdigest(),
        user_id=user_id,
        expires_at=datetime.now(UTC) + timedelta(days=1),
    ))
    await db.commit()
    return TokenResponse(access_token=token)
