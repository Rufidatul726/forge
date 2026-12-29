"""Regression tests for F-04: an exchange's turns and outcomes are stored together or not at all.

F-04: an exchange stored its turns, then its outcomes, in separate
transactions. A failure in between left a conversation whose audit records
were missing or contradicted it. The API route moved to append_exchange in
6d3a1a0; the CLI still made up to seven separate writes per exchange.
"""

import sqlite3
from pathlib import Path

import pytest
from forge.cli import app
from forge.providers.models import ChatMessage, GenerationResult
from forge.sessions import SessionStore, initialize_session_database
from typer.testing import CliRunner

EXCHANGE = [ChatMessage(role="user", content="question"), ChatMessage(role="assistant", content="answer")]


def _fail_outcome_inserts(root: Path, kind: str) -> None:
    """Make SQLite itself reject inserting one outcome kind, inside the transaction."""
    connection = sqlite3.connect(initialize_session_database(root))
    try:
        connection.execute(
            f"""
            CREATE TRIGGER fail_{kind}_outcome BEFORE INSERT ON outcomes
            WHEN NEW.kind = '{kind}'
            BEGIN SELECT RAISE(ABORT, 'injected outcome failure'); END
            """
        )
        connection.commit()
    finally:
        connection.close()


def _stored(store: SessionStore, session_id: str) -> tuple[list[str], list[str], str, int]:
    session = store.get(session_id)
    return (
        [turn.content for turn in session.turns],
        [outcome.kind for outcome in session.outcomes],
        session.summary.updated_at,
        session.summary.turn_count,
    )


@pytest.mark.parametrize("failing_kind", ["generation", "research"])
def test_failed_outcome_insert_commits_no_turns_and_no_timestamp(tmp_path: Path, failing_kind: str) -> None:
    store = SessionStore(tmp_path)
    session_id = store.create("chat").id
    before = _stored(store, session_id)
    _fail_outcome_inserts(tmp_path, failing_kind)

    with pytest.raises(sqlite3.DatabaseError, match="injected outcome failure"):
        store.append_exchange(
            session_id,
            EXCHANGE,
            "generation",
            {"done": True},
            additional_outcomes=[("agent_tool", {"name": "read_file", "ok": True}), ("research", {})],
        )

    # Neither the turns, the outcomes written before the failing one, nor
    # the session timestamp survive.
    assert _stored(store, session_id) == before == ([], [], before[2], 0)


@pytest.mark.parametrize(
    ("additional", "error"),
    [
        ([("", {})], ValueError),
        ([("x" * 81, {})], ValueError),
        ([("research", {"value": object()})], TypeError),
    ],
)
def test_invalid_outcomes_are_rejected_before_anything_is_written(tmp_path: Path, additional, error) -> None:
    store = SessionStore(tmp_path)
    session_id = store.create("chat").id
    before = _stored(store, session_id)

    with pytest.raises(error):
        store.append_exchange(session_id, EXCHANGE, "generation", {}, additional_outcomes=additional)

    assert _stored(store, session_id) == before


def test_exchange_stores_turns_and_every_outcome_in_order_with_one_timestamp(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session_id = store.create("chat").id

    store.append_exchange(
        session_id,
        EXCHANGE,
        "generation",
        {"model": "m", "done": True},
        additional_outcomes=[("agent_tool", {"name": "read_file", "ok": True}), ("research", {"performed": False})],
    )

    session = store.get(session_id)
    assert [turn.content for turn in session.turns] == ["question", "answer"]
    assert [(outcome.kind, outcome.payload) for outcome in session.outcomes] == [
        ("generation", {"model": "m", "done": True}),
        ("agent_tool", {"name": "read_file", "ok": True}),
        ("research", {"performed": False}),
    ]
    stamps = {turn.created_at for turn in session.turns} | {outcome.created_at for outcome in session.outcomes}
    assert stamps == {session.summary.updated_at}


def test_exchange_for_another_owners_session_writes_nothing(tmp_path: Path) -> None:
    alice = SessionStore(tmp_path, owner="alice")
    session_id = alice.create("private").id

    from forge.sessions import SessionNotFoundError

    with pytest.raises(SessionNotFoundError):
        SessionStore(tmp_path, owner="bob").append_exchange(session_id, EXCHANGE, "generation", {})

    assert _stored(alice, session_id)[:2] == ([], [])


# --- the CLI stores each exchange in one transaction ------------------------------


runner = CliRunner()


class _Provider:
    async def generate(self, payload):
        return GenerationResult(model=payload.model, content="The entry point is main.py.", done=True)


def _run_prompt(monkeypatch, root: Path):
    (root / "main.py").write_text("print('hello')\n", encoding="utf-8")
    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")
    monkeypatch.chdir(root)
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: _Provider())
    return runner.invoke(app, ["-p", "Explain this repository"])


def test_cli_prompt_stores_its_exchange_together(monkeypatch, tmp_path: Path) -> None:
    result = _run_prompt(monkeypatch, tmp_path)

    assert result.exit_code == 0, result.stdout
    store = SessionStore(tmp_path)
    (summary,) = store.list()
    session = store.get(summary.id)
    assert [turn.role for turn in session.turns] == ["user", "assistant"]
    assert [outcome.kind for outcome in session.outcomes] == ["generation", "research"]
    stamps = {turn.created_at for turn in session.turns} | {outcome.created_at for outcome in session.outcomes}
    assert len(stamps) == 1


def test_cli_prompt_whose_outcome_fails_stores_no_turns(monkeypatch, tmp_path: Path) -> None:
    _fail_outcome_inserts(tmp_path, "research")

    result = _run_prompt(monkeypatch, tmp_path)

    assert result.exit_code != 0
    store = SessionStore(tmp_path)
    (summary,) = store.list()
    assert _stored(store, summary.id)[:2] == ([], [])
