
import os
import uuid
import secrets

from typing import Dict, List
from dataclasses import dataclass

from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    Depends,
    Header,
    HTTPException,
    Request
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from openai import AsyncOpenAI


# ==========================================
# 1. SETTINGS
# ==========================================

load_dotenv()


@dataclass
class Settings:

    api_key: str = os.getenv("APP_API_KEY", "test-secret")

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")

    model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    cors_origins: tuple = (
        "http://localhost:3000",
        "http://localhost:5173"
    )


def get_settings():
    return Settings()


# ==========================================
# 2. PYDANTIC MODELS
# ==========================================

class SessionResponse(BaseModel):

    session_id: str


class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        description="Message must contain at least one character."
    )


class MessageResponse(BaseModel):

    role: str
    content: str


class ChatResponse(BaseModel):

    session_id: str
    reply: str


# ==========================================
# 3. IN-MEMORY SESSION STORE
# ==========================================

class SessionStore:

    def __init__(self):

        self.sessions: Dict[str, List[dict]] = {}

    def create_session(self):

        session_id = str(uuid.uuid4())

        self.sessions[session_id] = []

        return session_id

    def get_messages(self, session_id):

        return self.sessions.get(session_id)


_store = SessionStore()


def get_store():

    return _store


# ==========================================
# 4. LLM CLIENT
# ==========================================

class LLMClient:

    def __init__(self, api_key, model):

        self.api_key = api_key
        self.model = model

    async def generate(self, messages):

        if not self.api_key or "your_" in self.api_key.lower():

            raise RuntimeError("OpenAI API key is not configured.")

        client = AsyncOpenAI(
            api_key=self.api_key,
            max_retries=0
        )

        try:

            response = await client.chat.completions.create(
                model=self.model,
                messages=messages
            )

            return response.choices[0].message.content or ""

        finally:

            await client.close()


def get_llm_client(
    settings: Settings = Depends(get_settings)
):

    return LLMClient(
        settings.openai_api_key,
        settings.model
    )


# ==========================================
# 5. API KEY AUTHENTICATION
# ==========================================

async def require_api_key(
    x_api_key: str = Header(default=None, alias="x-api-key"),
    settings: Settings = Depends(get_settings)
):

    if not x_api_key:

        raise HTTPException(
            status_code=401,
            detail="API key is required."
        )

    if not secrets.compare_digest(
        x_api_key,
        settings.api_key
    ):

        raise HTTPException(
            status_code=403,
            detail="Invalid API key."
        )

    return True


# ==========================================
# 6. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Secured Chat API",
    version="1.0.0"
)


# ==========================================
# 7. CORS MIDDLEWARE
# ==========================================

settings_for_cors = get_settings()

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings_for_cors.cors_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "x-api-key"]
)


# ==========================================
# 8. CONSISTENT ERROR RESPONSES
# ==========================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.status_code,
                "message": str(exc.detail)
            }
        }
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):

    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": 422,
                "message": "Invalid request data.",
                "details": exc.errors()
            }
        }
    )


# ==========================================
# 9. PUBLIC HEALTH ROUTE
# ==========================================

@app.get("/health")
async def health():

    return {
        "status": "healthy"
    }


# ==========================================
# 10. CREATE SESSION
# ==========================================

@app.post(
    "/sessions",
    response_model=SessionResponse
)
async def create_session(
    authenticated: bool = Depends(require_api_key),
    store: SessionStore = Depends(get_store)
):

    session_id = store.create_session()

    return {
        "session_id": session_id
    }


# ==========================================
# 11. CHAT ROUTE
# ==========================================

@app.post(
    "/sessions/{session_id}/chat",
    response_model=ChatResponse
)
async def chat(
    session_id: str,
    request: ChatRequest,
    authenticated: bool = Depends(require_api_key),
    store: SessionStore = Depends(get_store),
    llm: LLMClient = Depends(get_llm_client)
):

    messages = store.get_messages(session_id)

    if messages is None:

        raise HTTPException(
            status_code=404,
            detail="Session not found."
        )

    # Reject messages longer than 2000 characters
    if len(request.message) > 2000:

        raise HTTPException(
            status_code=413,
            detail="Message cannot exceed 2000 characters."
        )

    messages.append({
        "role": "user",
        "content": request.message
    })

    # Send conversation history to the LLM
    full_messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        }
    ] + messages

    try:

        reply = await llm.generate(full_messages)

    except Exception as error:

        # Remove the failed user message from stored history
        messages.pop()

        raise HTTPException(
            status_code=502,
            detail="LLM service failed."
        ) from error

    messages.append({
        "role": "assistant",
        "content": reply
    })

    return {
        "session_id": session_id,
        "reply": reply
    }


# ==========================================
# 12. GET SESSION MESSAGES
# ==========================================

@app.get(
    "/sessions/{session_id}/messages",
    response_model=List[MessageResponse]
)
async def get_session_messages(
    session_id: str,
    authenticated: bool = Depends(require_api_key),
    store: SessionStore = Depends(get_store)
):

    messages = store.get_messages(session_id)

    if messages is None:

        raise HTTPException(
            status_code=404,
            detail="Session not found."
        )

    return messages
