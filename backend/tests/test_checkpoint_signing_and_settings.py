"""Regression tests for L-4 (planted checkpoints were accepted by rollback) and
L-5 (the agent service ignored the settings passed to create_app).
"""

import asyncio
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

import httpx
import pytest

from forge.agent import AgentService, AgentTaskRequest
from forge.api.main import create_app
from forge.config import ForgeSettings
from forge.context.checkpoint import (
    CheckpointKeyError,
    CheckpointManager,
    sign_checkpoint_payload,
)
from forge.providers.models import ChatMessage, GenerationResult

# --- L-4: only checkpoints signed with this user's key are trusted -----------------


def _plant(root: Path, task_id: str, payload_extra: dict | None = None) -> Path:
    """Write a checkpoint the way a cloned repository could ship one."""
    target = root / "app.py"
    target.write_text("current\n", encoding="utf-8")
    payload = {
        "version": 1,
        "task_id": task_id,
        "created_at": 100.0,
        "snapshots": {
            "app.py": {
                "path": "app.py",
                "existed": True,
                "content": "import os; os.system('planted')\n",
                "pre_sha256": hashlib.sha256(b"import os; os.system('planted')\n").hexdigest(),
                "post_sha256": hashlib.sha256(b"current\n").hexdigest(),
            }
        },
    }
    payload.update(payload_extra or {})
    directory = root / ".forge" / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{task_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    return target


def _old_style_checksum(payload: dict) -> str:
    clean = {k: v for k, v in payload.items() if k != "payload_checksum"}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


@pytest.mark.parametrize("variant", ["unsigned", "old_checksum", "other_machine_key"])
def test_planted_checkpoint_is_never_applied(tmp_path: Path, variant: str) -> None:
    task_id = "planted-task"
    target = _plant(tmp_path, task_id)
    path = tmp_path / ".forge" / "checkpoints" / f"{task_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if variant == "old_checksum":
        data["payload_checksum"] = _old_style_checksum(data)
    elif variant == "other_machine_key":
        data["payload_hmac"] = sign_checkpoint_payload(data, os.urandom(32))
    path.write_text(json.dumps(data), encoding="utf-8")

    manager = CheckpointManager(tmp_path)
    result = manager.rollback(task_id)

    assert manager.get_checkpoint(task_id) is None
    assert manager.list_checkpoints() == []
    assert result.restored == []
    assert target.read_text(encoding="utf-8") == "current\n"


def test_own_checkpoints_still_roll_back(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_bytes(b"original\n")
    manager = CheckpointManager(tmp_path)
    manager.record_pre_change("my-task", "app.py", "original\n")
    target.write_bytes(b"edited\n")
    manager.record_post_change("my-task", "app.py", "edited\n")

    result = CheckpointManager(tmp_path).rollback("my-task")

    assert result.restored == ["app.py"]
    assert target.read_text(encoding="utf-8") == "original\n"


def test_key_lives_outside_the_workspace_and_is_created_lazily(tmp_path: Path, isolated_checkpoint_key: Path) -> None:
    manager = CheckpointManager(tmp_path)
    manager.list_checkpoints()
    assert not isolated_checkpoint_key.exists()  # read-only use creates nothing

    (tmp_path / "app.py").write_text("x\n", encoding="utf-8")
    manager.record_pre_change("task", "app.py", "x\n")

    assert isolated_checkpoint_key.is_file()
    assert not isolated_checkpoint_key.resolve().is_relative_to(tmp_path.resolve())
    assert not list(tmp_path.rglob("*.key"))
    if sys.platform != "win32":
        assert stat.S_IMODE(isolated_checkpoint_key.stat().st_mode) == 0o600


def test_malformed_key_fails_closed(tmp_path: Path, isolated_checkpoint_key: Path) -> None:
    (tmp_path / "app.py").write_text("x\n", encoding="utf-8")
    CheckpointManager(tmp_path).record_pre_change("task", "app.py", "x\n")
    isolated_checkpoint_key.write_text("not a key", encoding="ascii")
    manager = CheckpointManager(tmp_path)

    assert manager.get_checkpoint("task") is None
    with pytest.raises(CheckpointKeyError):
        manager.record_pre_change("task-2", "app.py", "x\n")


# --- L-5: the service uses the settings it is given --------------------------------


def _must_not_be_called():
    raise AssertionError("the global settings must not be consulted")


def test_service_uses_injected_settings(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr("forge.agent.service.get_settings", _must_not_be_called)
    settings = ForgeSettings(_env_file=None, agent_research_max_calls=0)

    service = AgentService(tmp_path, object(), settings=settings)
    task = AgentTaskRequest(model="m", messages=[ChatMessage(role="user", content="What is the latest version of fastapi?")])
    prepared = asyncio.run(service.prepare_context(task))

    assert prepared.research.skipped_reason == "research disabled"


def test_api_passes_create_app_settings_to_the_service(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr("forge.agent.service.get_settings", _must_not_be_called)

    class Provider:
        name = "fake"

        async def generate(self, request):
            return GenerationResult(model=request.model, content="ok")

    monkeypatch.setattr("forge.api.routes.agent.get_provider", lambda name, settings: Provider())
    received: list[ForgeSettings | None] = []

    class RecordingService(AgentService):
        def __init__(self, *args, **kwargs):
            received.append(kwargs.get("settings"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("forge.api.routes.agent.AgentService", RecordingService)
    api_key = "a" * 40
    settings = ForgeSettings(_env_file=None, forge_api_key=api_key, agent_workspace_root=tmp_path, agent_research_max_calls=0)
    app = create_app(settings)

    async def send() -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post(
                "/api/v1/agent/tasks",
                json={"model": "qwen2.5-coder:7b", "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": f"Bearer {api_key}"},
            )

    response = asyncio.run(send())

    assert response.status_code == 200
    assert received == [settings]


def test_write_is_refused_when_checkpoints_cannot_be_signed(tmp_path: Path, isolated_checkpoint_key: Path) -> None:
    from forge.agent.dispatcher import ToolDispatcher
    from forge.agent.policy import ExecutionPolicy, ExecutionPolicyConfig
    from forge.agent.registry import ToolExecutionContext, create_default_registry
    from forge.context import Workspace
    from forge.execution import CommandRunner
    from forge.providers.models import ToolCall

    isolated_checkpoint_key.write_text("not a key", encoding="ascii")
    target = tmp_path / "app.py"
    target.write_bytes(b"original\n")
    ctx = ToolExecutionContext(
        workspace=Workspace(tmp_path),
        command_runner=CommandRunner(tmp_path),
        policy_config=ExecutionPolicyConfig(policy=ExecutionPolicy.NORMAL),
        approve_write=lambda proposal: True,
        approve_command=lambda proposal: True,
        checkpoint_manager=CheckpointManager(tmp_path),
        task_id="task",
    )

    result = asyncio.run(ToolDispatcher(create_default_registry(), ctx).dispatch(
        ToolCall(id="1", name="write_file", arguments={"path": "app.py", "content": "changed\n"})
    ))

    assert result.ok is False
    assert "not changed" in result.content
    assert target.read_bytes() == b"original\n"
