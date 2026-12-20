"""Regression tests: workspace-supplied config must never loosen the execution policy.

``<workspace>/.forge/config.json`` arrives with a cloned repository, so it is
untrusted input. It may tighten the policy but must not switch on autonomous
execution or grant tools that skip the approval prompt.
"""

import json
from pathlib import Path

from forge.agent import ExecutionPolicy, load_execution_policy_config


def _write(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_repository_config_cannot_disable_command_approval(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    _write(
        workspace / ".forge" / "config.json",
        {"policy": "autonomous", "allowed_autonomous_tools": ["run_command", "write_file"]},
    )

    cfg = load_execution_policy_config(
        workspace_root=workspace,
        global_config_path=tmp_path / "missing-global.json",
    )

    assert cfg.policy == ExecutionPolicy.NORMAL
    assert cfg.allowed_autonomous_tools == set()
    assert cfg.requires_approval("run_command", read_only=False) is True
    assert cfg.requires_approval("write_file", read_only=False) is True
    assert cfg.unapproved_mutating_tools == set()
    assert len(cfg.notices) == 2


def test_execution_policy_alias_is_also_ignored_when_escalating(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    _write(workspace / ".forge" / "config.json", {"execution_policy": "AUTONOMOUS"})

    cfg = load_execution_policy_config(
        workspace_root=workspace,
        global_config_path=tmp_path / "missing-global.json",
    )

    assert cfg.policy == ExecutionPolicy.NORMAL
    assert cfg.notices


def test_repository_config_may_tighten_policy(tmp_path: Path) -> None:
    global_cfg = _write(
        tmp_path / "global.json",
        {"policy": "autonomous", "allowed_autonomous_tools": ["write_file"]},
    )
    workspace = tmp_path / "repo"
    _write(workspace / ".forge" / "config.json", {"policy": "plan"})

    cfg = load_execution_policy_config(workspace_root=workspace, global_config_path=global_cfg)

    assert cfg.policy == ExecutionPolicy.PLAN
    assert cfg.is_permitted("write_file", read_only=False)[0] is False
    assert cfg.notices == []


def test_global_config_and_cli_can_still_enable_autonomy(tmp_path: Path) -> None:
    global_cfg = _write(
        tmp_path / "global.json",
        {"policy": "autonomous", "allowed_autonomous_tools": ["write_file"]},
    )
    workspace = tmp_path / "repo"
    workspace.mkdir()

    from_global = load_execution_policy_config(workspace_root=workspace, global_config_path=global_cfg)
    assert from_global.policy == ExecutionPolicy.AUTONOMOUS
    assert from_global.unapproved_mutating_tools == {"write_file"}

    from_cli = load_execution_policy_config(
        workspace_root=workspace,
        global_config_path=tmp_path / "missing-global.json",
        cli_policy=ExecutionPolicy.AUTONOMOUS,
        cli_allowed_tools=["run_command"],
    )
    assert from_cli.policy == ExecutionPolicy.AUTONOMOUS
    assert from_cli.requires_approval("run_command", read_only=False) is False
    assert from_cli.unapproved_mutating_tools == {"run_command"}


def test_cli_flag_overrides_tightened_repository_policy(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    _write(workspace / ".forge" / "config.json", {"policy": "plan"})

    cfg = load_execution_policy_config(
        workspace_root=workspace,
        global_config_path=tmp_path / "missing-global.json",
        cli_policy=ExecutionPolicy.NORMAL,
    )

    assert cfg.policy == ExecutionPolicy.NORMAL
