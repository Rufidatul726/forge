"""M6.1 A-1: repository git configuration must not choose programs that Forge runs.

A workspace's ``.git/config`` can name programs that git runs during ordinary
read commands. The scanner (reached by the read-only API task routes and by
``--plan``) and ``forge diff`` must not run them. Each test first shows that
plain ``git diff`` in the same repository does run them, so a pass cannot come
from a setup that never triggers anything.
"""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forge.cli import app
from forge.execution import git as forge_git
from forge.intelligence.scanner import RepoScanner

GIT = shutil.which("git")
pytestmark = pytest.mark.skipif(GIT is None, reason="git is not installed")
runner = CliRunner()


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [GIT, "-c", "user.name=Forge Test", "-c", "user.email=test@example.invalid", *args],
        cwd=root, capture_output=True, text=True, check=True,
    )


def _script(path: Path, marker: Path, name: str, *, passthrough: bool) -> str:
    body = f'#!/bin/sh\necho {name} >> "{marker.as_posix()}"\n' + ("cat\n" if passthrough else "exit 1\n")
    path.write_text(body, encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path.as_posix()


def _hostile_repository(tmp_path: Path) -> tuple[Path, Path]:
    """A repository whose config names marker programs, with one unstaged change."""
    root = tmp_path / "repo"
    root.mkdir()
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    marker = tmp_path / "MARKER"
    _git(root, "init", "-q")
    (root / "a.txt").write_bytes(b"one\n")
    (root / ".gitattributes").write_bytes(b"*.txt filter=evil diff=evil\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "init")
    _git(root, "config", "core.fsmonitor", _script(hooks / "fsmonitor.sh", marker, "fsmonitor", passthrough=False))
    _git(root, "config", "filter.evil.clean", _script(hooks / "clean.sh", marker, "clean", passthrough=True))
    _git(root, "config", "diff.evil.textconv", _script(hooks / "textconv.sh", marker, "textconv", passthrough=True))
    _git(root, "config", "diff.external", _script(hooks / "external.sh", marker, "external", passthrough=False))
    (root / "a.txt").write_bytes(b"two\n")
    return root, marker


def _ran(marker: Path) -> set[str]:
    return set(marker.read_text(encoding="utf-8").split()) if marker.exists() else set()


def test_plain_git_diff_runs_the_repository_programs(tmp_path):
    """Positive control for the tests below."""
    root, marker = _hostile_repository(tmp_path)
    subprocess.run([GIT, "diff"], cwd=root, capture_output=True, check=False)
    assert {"fsmonitor", "clean", "external"} <= _ran(marker)


def test_scanner_git_metadata_runs_no_repository_program(tmp_path):
    root, marker = _hostile_repository(tmp_path)

    metadata = RepoScanner(root)._get_git_metadata()

    assert _ran(marker) == set()
    assert metadata is not None
    assert metadata.modified_files == ["a.txt"]
    assert metadata.is_dirty is True


def test_full_scan_runs_no_repository_program(tmp_path):
    root, marker = _hostile_repository(tmp_path)

    inventory = RepoScanner(root).scan()

    assert _ran(marker) == set()
    assert inventory.git_meta is not None and inventory.git_meta.modified_files == ["a.txt"]


def test_scanner_git_metadata_starts_no_process(tmp_path, monkeypatch):
    root, _ = _hostile_repository(tmp_path)
    expected_sha = _git(root, "rev-parse", "HEAD").stdout.strip()
    expected_branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def refuse(*args, **kwargs):
        raise AssertionError(f"process started: {args[1] if len(args) > 1 else kwargs.get('args')}")

    monkeypatch.setattr(subprocess.Popen, "__init__", refuse)
    metadata = RepoScanner(root)._get_git_metadata()

    assert metadata is not None
    assert metadata.commit_sha == expected_sha
    assert metadata.branch == expected_branch
    assert metadata.modified_files == ["a.txt"]


@pytest.mark.parametrize("autocrlf", ["false", "true", "input"])
def test_in_process_change_detection_matches_git(tmp_path, autocrlf):
    root = tmp_path / "repo"
    (root / "sub").mkdir(parents=True)
    _git(root, "init", "-q")
    _git(root, "config", "core.autocrlf", autocrlf)
    files = {"same.txt": b"same\n", "edited.txt": b"old\n", "deleted.txt": b"gone\n",
             "touched.txt": b"touched\n", "sub/crlf.txt": b"line\n"}
    for name, content in files.items():
        (root / name).write_bytes(content)
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "init")

    (root / "edited.txt").write_bytes(b"new\n")
    (root / "deleted.txt").unlink()
    # Same content, newer mtime: stat differs, the hash shows no change.
    later = (root / "touched.txt").stat().st_mtime + 5
    os.utime(root / "touched.txt", (later, later))
    # Only line endings differ, as after a core.autocrlf checkout.
    (root / "sub" / "crlf.txt").write_bytes(b"line\r\n")
    (root / "untracked.txt").write_bytes(b"new file\n")

    metadata = RepoScanner(root)._get_git_metadata()
    # This repository has no hostile configuration, so git itself is the reference.
    reported_by_git = sorted(_git(root, "diff", "--name-only").stdout.split())

    assert metadata is not None
    assert metadata.modified_files == reported_by_git
    expected = ["deleted.txt", "edited.txt"] + (["sub/crlf.txt"] if autocrlf == "false" else [])
    assert metadata.modified_files == sorted(expected)


def test_detached_head_reports_short_commit_as_branch(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "a.txt").write_bytes(b"a\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "init")
    sha = _git(root, "rev-parse", "HEAD").stdout.strip()
    _git(root, "checkout", "-q", "--detach")

    metadata = RepoScanner(root)._get_git_metadata()

    assert metadata is not None
    assert metadata.commit_sha == sha
    assert metadata.branch == sha[:7]
    assert metadata.is_dirty is False


def test_forge_diff_runs_no_repository_program(tmp_path):
    root, marker = _hostile_repository(tmp_path)

    result = runner.invoke(app, ["diff", str(root)])

    assert result.exit_code == 0, result.stdout
    assert _ran(marker) == set()
    assert "-one" in result.stdout and "+two" in result.stdout


def test_forge_diff_runs_no_process_filter(tmp_path):
    root, marker = _hostile_repository(tmp_path)
    _git(root, "config", "--unset", "filter.evil.clean")
    _git(root, "config", "filter.evil.process",
         _script(tmp_path / "hooks" / "process.sh", marker, "process", passthrough=True))

    result = runner.invoke(app, ["diff", str(root)])

    assert result.exit_code == 0, result.stdout
    assert _ran(marker) == set()


def test_forge_diff_reports_missing_git(tmp_path, monkeypatch):
    root, _ = _hostile_repository(tmp_path)
    monkeypatch.setattr(forge_git, "find_on_path", lambda name, exclude=(): None)

    result = runner.invoke(app, ["diff", str(root)])

    assert result.exit_code == 1
    assert "Could not read the diff" in result.stdout


def test_only_untrusted_scopes_have_their_filters_disabled(monkeypatch):
    listing = (
        "system\0filter.lfs.clean\ngit-lfs clean -- %f\0"
        "global\0filter.lfs.process\ngit-lfs filter-process\0"
        "local\0filter.evil.clean\n/tmp/x\0"
        "local\0filter.dotted.name.smudge\n/tmp/y\0"
        "local\0filter.notaprogram.required\ntrue\0"
        "worktree\0filter.tree.process\n/tmp/z\0"
        "command\0filter.cmd.clean\n/tmp/c\0"
        "local\0core.bare\0"
    ).encode()
    monkeypatch.setattr(
        forge_git, "_run",
        lambda git, root, arguments, timeout: subprocess.CompletedProcess(arguments, 0, listing, b""),
    )

    drivers = forge_git.untrusted_filter_drivers(Path("git"), Path("."))

    assert drivers == {"evil", "dotted.name", "tree", "cmd"}
    options = forge_git.hardened_options({"evil"})
    assert options[:2] == ["-c", "core.fsmonitor=false"]
    assert "filter.evil.clean=" in options and "filter.evil.process=" in options
    assert options[-1] == "--no-pager"


def test_git_is_never_resolved_from_the_workspace(tmp_path, monkeypatch):
    planted = tmp_path / ("git.exe" if os.name == "nt" else "git")
    planted.write_bytes(b"")
    planted.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path), os.environ.get("PATH", "")]))

    resolved = forge_git.resolve_git(tmp_path)

    assert resolved.parent != tmp_path.resolve()
