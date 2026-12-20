"""Regression tests: sessions and research reports are private to their owner.

Before ownership existed, every authenticated caller could list, read and
delete every session and research report. In OIDC mode that let one user see
and remove another user's conversations.
"""

import asyncio
import sqlite3
from pathlib import Path

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from forge.api.auth import AuthenticationError, authenticate_bearer, clear_jwks_cache
from forge.api.main import create_app
from forge.config import LOCAL_OWNER, ForgeSettings
from forge.providers.models import ChatMessage
from forge.research.models import ResearchQuery, ResearchReport, ResearchStatus
from forge.research.storage import ResearchStore
from forge.sessions import SessionNotFoundError, SessionStore

ISSUER = "https://issuer.example"
AUDIENCE = "forge-api"


# --- Store level --------------------------------------------------------------


def test_sessions_are_invisible_to_other_owners(tmp_path: Path) -> None:
    alice = SessionStore(tmp_path, owner="oidc:alice")
    bob = SessionStore(tmp_path, owner="oidc:bob")
    session = alice.create("Alice's chat")
    alice.append_turns(session.id, [ChatMessage(role="user", content="private question")])

    assert [item.id for item in alice.list()] == [session.id]
    assert bob.list() == []
    with pytest.raises(SessionNotFoundError):
        bob.get(session.id)
    with pytest.raises(SessionNotFoundError):
        bob.append_turns(session.id, [ChatMessage(role="user", content="injected")])
    with pytest.raises(SessionNotFoundError):
        bob.append_outcome(session.id, "generation", {})
    with pytest.raises(SessionNotFoundError):
        bob.delete(session.id)

    # Bob's attempts changed nothing.
    assert [turn.content for turn in alice.get(session.id).turns] == ["private question"]


def test_local_owner_is_the_default(tmp_path: Path) -> None:
    created = SessionStore(tmp_path).create("CLI chat")

    assert SessionStore(tmp_path, owner=LOCAL_OWNER).get(created.id).summary.title == "CLI chat"
    assert SessionStore(tmp_path, owner="oidc:alice").list() == []


def test_legacy_sessions_migrate_to_local_owner(tmp_path: Path) -> None:
    database = tmp_path / ".forge" / "sessions.sqlite3"
    database.parent.mkdir()
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY);
            CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
            CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE outcomes (id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                kind TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL);
            INSERT INTO schema_migrations VALUES (1);
            INSERT INTO sessions VALUES ('a' || hex(randomblob(15)), 'Old chat',
                '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
            """
        )
    connection.close()

    local = SessionStore(tmp_path)

    assert [item.title for item in local.list()] == ["Old chat"]
    assert SessionStore(tmp_path, owner="oidc:alice").list() == []
    with sqlite3.connect(database) as connection:
        indexes = {row[1] for row in connection.execute("PRAGMA index_list(turns)")}
        versions = {row[0] for row in connection.execute("SELECT version FROM schema_migrations")}
    connection.close()
    assert "idx_turns_session" in indexes
    assert versions == {1, 2}


def test_research_reports_are_invisible_to_other_owners(tmp_path: Path) -> None:
    report = ResearchReport(query=ResearchQuery(query="pydantic"), status=ResearchStatus.COMPLETED)
    ResearchStore(tmp_path, owner="oidc:alice").save_report(report)

    assert ResearchStore(tmp_path, owner="oidc:alice").get_report(report.research_id) is not None
    bob = ResearchStore(tmp_path, owner="oidc:bob")
    assert bob.get_report(report.research_id) is None
    assert bob.list_reports() == []
    with pytest.raises(PermissionError):
        bob.save_report(report)  # cannot overwrite Alice's report by reusing its id
    assert ResearchStore(tmp_path, owner="oidc:alice").get_report(report.research_id) is not None


# --- HTTP level, two OIDC users ------------------------------------------------


@pytest.fixture
def oidc(monkeypatch):
    clear_jwks_cache()
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key(), as_dict=True)
    jwk["kid"] = "key-1"
    jwks = jwt.PyJWKSet.from_dict({"keys": [jwk]})

    async def fake_get_jwks(settings, *, force_refresh=False):
        return jwks

    monkeypatch.setattr("forge.api.auth._get_jwks", fake_get_jwks)

    def token(claims: dict) -> str:
        base = {"iss": ISSUER, "aud": AUDIENCE, "exp": 4102444800}
        return jwt.encode({**base, **claims}, private_key, algorithm="RS256", headers={"kid": "key-1"})

    return token


def _settings(workspace: Path) -> ForgeSettings:
    return ForgeSettings(
        _env_file=None,
        auth_mode="oidc",
        oidc_issuer=ISSUER,
        oidc_audience=AUDIENCE,
        agent_workspace_root=workspace,
    )


def _call(app, method: str, path: str, token: str, body: dict | None = None) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(
                method, path, json=body, headers={"Authorization": f"Bearer {token}"}
            )

    return asyncio.run(send())


def test_oidc_users_cannot_reach_each_others_sessions(oidc, tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    alice, bob = oidc({"sub": "alice"}), oidc({"sub": "bob"})

    created = _call(app, "POST", "/api/v1/sessions", alice, {"title": "Alice only"})
    assert created.status_code == 200
    session_id = created.json()["id"]

    assert [s["id"] for s in _call(app, "GET", "/api/v1/sessions", alice).json()] == [session_id]
    assert _call(app, "GET", "/api/v1/sessions", bob).json() == []
    assert _call(app, "GET", f"/api/v1/sessions/{session_id}", bob).status_code == 404
    assert _call(app, "DELETE", f"/api/v1/sessions/{session_id}", bob).status_code == 404
    task = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "session_id": session_id}
    assert _call(app, "POST", "/api/v1/agent/tasks", bob, task).status_code == 404
    assert _call(app, "POST", "/api/v1/agent/tasks/stream", bob, task).status_code == 404

    # Still intact for its owner.
    assert _call(app, "GET", f"/api/v1/sessions/{session_id}", alice).status_code == 200
    assert _call(app, "DELETE", f"/api/v1/sessions/{session_id}", alice).status_code == 204


def test_oidc_users_cannot_read_each_others_research(oidc, tmp_path: Path) -> None:
    report = ResearchReport(query=ResearchQuery(query="pydantic"), status=ResearchStatus.COMPLETED)
    ResearchStore(tmp_path, owner="oidc:alice").save_report(report)
    app = create_app(_settings(tmp_path))
    alice, bob = oidc({"sub": "alice"}), oidc({"sub": "bob"})

    assert _call(app, "GET", f"/api/v1/research/{report.research_id}", alice).status_code == 200
    assert _call(app, "GET", f"/api/v1/research/{report.research_id}", bob).status_code == 404
    assert _call(app, "GET", f"/api/v1/research/{report.research_id}/sources", bob).status_code == 404


def test_oidc_users_do_not_see_operator_sessions(oidc, tmp_path: Path) -> None:
    SessionStore(tmp_path).create("Operator chat")  # e.g. created from the CLI
    app = create_app(_settings(tmp_path))

    assert _call(app, "GET", "/api/v1/sessions", oidc({"sub": "alice"})).json() == []


def test_token_without_subject_is_rejected(oidc, tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    no_subject = oidc({})

    assert _call(app, "GET", "/api/v1/sessions", no_subject).status_code == 401
    with pytest.raises(AuthenticationError):
        asyncio.run(authenticate_bearer(no_subject, _settings(tmp_path)))


def test_authentication_returns_owner_identity(oidc, tmp_path: Path) -> None:
    assert asyncio.run(authenticate_bearer(oidc({"sub": "alice"}), _settings(tmp_path))) == "oidc:alice"
    api_key_settings = ForgeSettings(_env_file=None, forge_api_key="k" * 40)
    assert asyncio.run(authenticate_bearer("k" * 40, api_key_settings)) == LOCAL_OWNER
