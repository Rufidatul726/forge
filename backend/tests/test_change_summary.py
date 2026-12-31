"""M6.3: post-run change summary (design §4.9).

The runner snapshots the workspace (path, size, mtime) before and after
every command, on any backend, and the result lists what was added,
modified and deleted, capped at 200, plus new links pointing outside the
workspace. The model, the CLI, the session record and the audit event all
see it. It makes command changes visible; it does not undo them.
"""

import asyncio
import logging
import os
import subprocess
from pathlib import Path, PurePosixPath

import pytest
from typer.testing import CliRunner

from forge.agent.policy import ExecutionPolicy, ExecutionPolicyConfig
from forge.agent.registry import ToolExecutionContext, _handle_run_command
from forge.agent.schemas import RunCommandArgs
from forge.cli import app
from forge.context import Workspace
from forge.execution import CommandRunner
from forge.execution import changes as changes_module
from forge.execution.changes import compare, describe, snapshot
from forge.execution.models import BackendCapabilities, ChangeSummary, CommandResult, IsolationLevel

cli = CliRunner()


def _run(root: Path, code: str) -> CommandResult:
    return asyncio.run(CommandRunner(root).run(["python", "-c", code], approve=lambda p: True))


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("creating a symlink needs Developer Mode or elevation on this host")


# --- What a real host command changed ------------------------------------------------


def test_added_modified_and_deleted_files_are_reported(tmp_path):
    (tmp_path / "keep.txt").write_text("same", encoding="utf-8")
    (tmp_path / "edit.txt").write_text("old", encoding="utf-8")
    (tmp_path / "gone.txt").write_text("bye", encoding="utf-8")
    result = _run(
        tmp_path,
        "import os, pathlib; pathlib.Path('pkg').mkdir(); pathlib.Path('pkg/new.py').write_text('x');"
        "pathlib.Path('edit.txt').write_text('a longer body'); os.remove('gone.txt')",
    )
    summary = result.changes
    assert summary.available
    assert (summary.added, summary.modified, summary.deleted) == (("pkg/new.py",), ("edit.txt",), ("gone.txt",))
    assert (summary.changed_count, summary.truncated, summary.outside_links) == (3, False, ())


def test_a_command_that_changes_nothing_reports_nothing(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    summary = _run(tmp_path, "print(open('a.txt').read())").changes
    assert summary.available and summary.changed_count == 0
    assert describe(summary) == "Workspace changes: none detected."


def test_a_same_size_rewrite_is_seen_through_its_mtime(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("aaaa", encoding="utf-8")
    os.utime(target, ns=(1_000_000_000, 1_000_000_000))
    summary = _run(tmp_path, "open('a.txt', 'w').write('bbbb')").changes
    assert summary.modified == ("a.txt",)


def test_ignored_and_credential_paths_are_not_walked_or_reported(tmp_path):
    for directory in ("node_modules", ".git", ".venv", ".ssh", "secrets"):
        (tmp_path / directory).mkdir()
    summary = _run(
        tmp_path,
        "import pathlib\n"
        "for p in ['node_modules/x.js', '.git/HEAD', '.venv/y', '.ssh/id_rsa', 'secrets/k', '.env', 'srv.pem', 'ok.txt']:\n"
        "    pathlib.Path(p).write_text('t')",
    ).changes
    # Credential paths stay out of what the model sees, as for every workspace tool.
    assert summary.added == ("ok.txt",)


# --- Links -----------------------------------------------------------------------------


def test_a_new_link_pointing_outside_is_flagged(tmp_path):
    root, outside = tmp_path / "ws", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("s", encoding="utf-8")
    before = snapshot(root)
    _symlink(root / "leak", outside / "secret.txt")
    _symlink(root / "inner", root)  # resolves inside: listed as added, not flagged
    summary = compare(before, snapshot(root))
    assert summary.added == ("inner", "leak")
    assert summary.outside_links == ("leak",)


def test_a_dangling_link_to_an_absolute_path_is_flagged(tmp_path):
    before = snapshot(tmp_path)
    _symlink(tmp_path / "leak", Path("/definitely/not/here/id_rsa"))
    assert compare(before, snapshot(tmp_path)).outside_links == ("leak",)


def test_an_existing_outside_link_is_not_reported_again_but_a_retargeted_one_is(tmp_path):
    root, outside = tmp_path / "ws", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    _symlink(root / "old", outside)
    _symlink(root / "moved", outside)
    before = snapshot(root)
    (root / "moved").unlink()
    _symlink(root / "moved", tmp_path)
    summary = compare(before, snapshot(root))
    assert summary.outside_links == ("moved",)
    assert summary.modified == ("moved",)


def test_links_are_never_followed(tmp_path):
    root, outside = tmp_path / "ws", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    _symlink(root / "dir", outside)
    before = snapshot(root)
    (outside / "planted.txt").write_text("x", encoding="utf-8")
    # A change behind the link is outside the workspace and not seen.
    assert compare(before, snapshot(root)).changed_count == 0


@pytest.mark.skipif(os.name != "nt", reason="directory junctions are Windows only")
def test_a_new_windows_junction_pointing_outside_is_flagged(tmp_path):
    root, outside = tmp_path / "ws", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    before = snapshot(root)
    # As `mklink /J` makes it: no privilege needed.
    subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "j"), str(outside)], check=True, capture_output=True)
    (outside / "behind.txt").write_text("x", encoding="utf-8")
    summary = compare(before, snapshot(root))
    assert summary.added == ("j",)
    assert summary.outside_links == ("j",)


# --- Bounds ----------------------------------------------------------------------------


def test_listed_paths_are_capped_and_the_counts_are_not(tmp_path):
    before = {f"old{i}": changes_module._File(1, 1) for i in range(150)}
    after = {f"new{i:03}": changes_module._File(1, 1) for i in range(150)}
    summary = compare(before, after)
    assert (summary.added_count, summary.deleted_count) == (150, 150)
    assert len(summary.added) + len(summary.deleted) == 200
    assert summary.truncated


def test_too_large_a_workspace_makes_the_summary_unknown_and_still_runs(tmp_path, monkeypatch):
    for i in range(5):
        (tmp_path / f"f{i}").write_text("x", encoding="utf-8")
    monkeypatch.setattr(changes_module, "MAX_SNAPSHOT_ENTRIES", 3)
    result = _run(tmp_path, "open('ran.txt', 'w').write('yes')")
    assert (tmp_path / "ran.txt").exists()
    assert not result.changes.available
    assert "more than 3 entries" in result.changes.reason
    assert describe(result.changes).startswith("Workspace changes: unknown (")


def test_the_description_stays_within_its_budget():
    summary = compare({}, {f"dir/{'x' * 100}{i:03}.py": changes_module._File(1, 1) for i in range(200)})
    text = describe(summary, max_chars=1500)
    assert len(text) <= 1500
    shown = text.count("\n  A ")
    assert text.endswith(f"... {200 - shown} more not shown")


def test_a_long_outside_link_warning_is_bounded():
    summary = ChangeSummary(added=tuple(f"{'l' * 200}{i}" for i in range(50)), added_count=50,
                            outside_links=tuple(f"{'l' * 200}{i}" for i in range(50)))
    assert len(describe(summary, max_chars=1500)) <= 1500


# --- Who sees it -------------------------------------------------------------------------


class _WritingSandbox:
    """Writes files as a sandboxed command would, and floods the output."""

    name = "docker"

    def __init__(self, root: Path, count: int, output_chars: int = 0):
        self.root, self.count, self.output_chars = root, count, output_chars

    def locate(self, name, workspace_root):
        return PurePosixPath(name)

    async def preflight(self, workspace_root):
        return BackendCapabilities("docker", IsolationLevel.CONTAINER, "none", True, True, image_id="sha256:" + "e" * 64)

    async def execute(self, proposal, *, max_output_bytes):
        for i in range(self.count):
            (self.root / f"{'n' * 150}{i:03}.txt").write_text("x", encoding="utf-8")
        return CommandResult(
            executable="pytest", working_directory=".", exit_code=0, stdout="o" * self.output_chars,
            stderr="e" * self.output_chars, stdout_truncated=False, stderr_truncated=False, timed_out=False,
            duration_ms=1.0,
        )


def _tool(tmp_path, backend):
    ctx = ToolExecutionContext(
        workspace=Workspace(tmp_path), command_runner=CommandRunner(tmp_path, backend=backend),
        approve_write=lambda p: True, approve_command=lambda p: True,
        policy_config=ExecutionPolicyConfig(policy=ExecutionPolicy.NORMAL),
    )
    return asyncio.run(_handle_run_command(RunCommandArgs(argv=["pytest"]), ctx))


def test_the_model_sees_the_changed_paths_and_the_outcome_carries_the_counts(tmp_path):
    result = _tool(tmp_path, _WritingSandbox(tmp_path, 2))
    assert "Workspace changes: 2 added, 0 modified, 0 deleted (not checkpointed)." in result.content
    assert f"  A {'n' * 150}000.txt" in result.content
    assert (result.command_changed_path_count, result.command_outside_link_count) == (2, 0)


def test_the_tool_result_stays_inside_its_size_limit_with_full_output_and_many_changes(tmp_path):
    # 31,000 characters of stdout and of stderr, plus 300 long changed paths.
    result = _tool(tmp_path, _WritingSandbox(tmp_path, 300, output_chars=40_000))
    assert result.command_status == "passed"
    assert len(result.content) <= 64_000
    assert "more not shown" in result.content
    assert result.command_changed_path_count == 300


def test_the_audit_end_event_carries_the_counts(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="forge.execution")
    asyncio.run(CommandRunner(tmp_path, backend=_WritingSandbox(tmp_path, 3)).run(["pytest"], approve=lambda p: True))
    finished = [r.execution for r in caplog.records if getattr(r, "execution", {}).get("event") == "command_finished"]
    assert (finished[0]["changed_path_count"], finished[0]["outside_link_count"]) == (3, 0)
    # Paths stay in the result, not the log.
    assert "n" * 150 not in caplog.text


def test_an_unavailable_summary_is_none_in_the_audit_event_not_zero(tmp_path, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="forge.execution")

    def fails(root, **kwargs):
        raise changes_module.SnapshotError("a directory could not be read (PermissionError)")

    monkeypatch.setattr(changes_module, "snapshot", fails)
    _run(tmp_path, "pass")
    finished = [r.execution for r in caplog.records if getattr(r, "execution", {}).get("event") == "command_finished"]
    assert finished[0]["changed_path_count"] is None


def test_forge_run_prints_the_summary(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shown = cli.invoke(
        app, ["run", "--workspace", str(tmp_path), "--", "python", "-c", "open('made.txt', 'w').write('x')"],
        input="y\n",
    )
    assert shown.exit_code == 0, shown.stdout
    assert "Workspace changes: 1 added, 0 modified, 0 deleted" in shown.stdout
    assert "A made.txt" in shown.stdout
