
import pytest

from fastapi.testclient import TestClient

from secure_api import (
    app,
    Settings,
    get_settings,
    get_store,
    get_llm_client,
    SessionStore
)


# ==========================================
# 1. MOCK LLM
# ==========================================

class MockLLM:

    def __init__(self, should_fail=False):

        self.should_fail = should_fail

    async def generate(self, messages):

        if self.should_fail:

            raise RuntimeError("Mock LLM failure")

        return "This is a mocked AI response."


# ==========================================
# 2. TEST FIXTURE
# ==========================================

@pytest.fixture
def client():

    test_settings = Settings(
        api_key="test-secret",
        openai_api_key="",
        model="test-model"
    )

    test_store = SessionStore()

    app.dependency_overrides[get_settings] = (
        lambda: test_settings
    )

    app.dependency_overrides[get_store] = (
        lambda: test_store
    )

    app.dependency_overrides[get_llm_client] = (
        lambda: MockLLM()
    )

    with TestClient(app) as test_client:

        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def auth_headers():

    return {
        "x-api-key": "test-secret"
    }


# ==========================================
# 3. HEALTH TEST
# ==========================================

def test_health_public(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


# ==========================================
# 4. MISSING API KEY
# ==========================================

def test_missing_api_key(client):

    response = client.post("/sessions")

    assert response.status_code == 401

    assert response.json()["error"]["code"] == 401


# ==========================================
# 5. WRONG API KEY
# ==========================================

def test_wrong_api_key(client):

    response = client.post(
        "/sessions",
        headers={
            "x-api-key": "wrong-key"
        }
    )

    assert response.status_code == 403


# ==========================================
# 6. CREATE SESSION
# ==========================================

def test_create_session(client, auth_headers):

    response = client.post(
        "/sessions",
        headers=auth_headers
    )

    assert response.status_code == 200

    assert "session_id" in response.json()


# ==========================================
# 7. SUCCESSFUL CHAT
# ==========================================

def test_successful_chat(client, auth_headers):

    create_response = client.post(
        "/sessions",
        headers=auth_headers
    )

    session_id = create_response.json()["session_id"]

    response = client.post(
        f"/sessions/{session_id}/chat",
        headers=auth_headers,
        json={
            "message": "Hello"
        }
    )

    assert response.status_code == 200

    assert response.json()["reply"] == (
        "This is a mocked AI response."
    )


# ==========================================
# 8. EMPTY MESSAGE
# ==========================================

def test_empty_message_returns_422(client, auth_headers):

    create_response = client.post(
        "/sessions",
        headers=auth_headers
    )

    session_id = create_response.json()["session_id"]

    response = client.post(
        f"/sessions/{session_id}/chat",
        headers=auth_headers,
        json={
            "message": ""
        }
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == 422


# ==========================================
# 9. MESSAGE TOO LONG
# ==========================================

def test_message_too_long_returns_413(client, auth_headers):

    create_response = client.post(
        "/sessions",
        headers=auth_headers
    )

    session_id = create_response.json()["session_id"]

    response = client.post(
        f"/sessions/{session_id}/chat",
        headers=auth_headers,
        json={
            "message": "A" * 2001
        }
    )

    assert response.status_code == 413


# ==========================================
# 10. UNKNOWN SESSION
# ==========================================

def test_unknown_session_returns_404(client, auth_headers):

    response = client.post(
        "/sessions/unknown-session/chat",
        headers=auth_headers,
        json={
            "message": "Hello"
        }
    )

    assert response.status_code == 404


# ==========================================
# 11. GET SESSION MESSAGES
# ==========================================

def test_get_session_messages(client, auth_headers):

    create_response = client.post(
        "/sessions",
        headers=auth_headers
    )

    session_id = create_response.json()["session_id"]

    client.post(
        f"/sessions/{session_id}/chat",
        headers=auth_headers,
        json={
            "message": "Hello"
        }
    )

    response = client.get(
        f"/sessions/{session_id}/messages",
        headers=auth_headers
    )

    assert response.status_code == 200

    assert len(response.json()) == 2

    assert response.json()[0]["role"] == "user"

    assert response.json()[1]["role"] == "assistant"


# ==========================================
# 12. LLM FAILURE
# ==========================================

def test_llm_failure_returns_502(client, auth_headers):

    app.dependency_overrides[get_llm_client] = (
        lambda: MockLLM(should_fail=True)
    )

    create_response = client.post(
        "/sessions",
        headers=auth_headers
    )

    session_id = create_response.json()["session_id"]

    response = client.post(
        f"/sessions/{session_id}/chat",
        headers=auth_headers,
        json={
            "message": "Hello"
        }
    )

    assert response.status_code == 502

    assert response.json()["error"]["code"] == 502
