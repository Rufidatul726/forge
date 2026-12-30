"""T-LN-06 (A-9): Windows directory junctions in the workspace.

A junction redirects a directory like a symlink but needs no privilege to
create, and ``Path.is_symlink()``/``os.path.islink()`` report it as False.
Reads and writes through a junction pointing outside the workspace, or at an
excluded directory, were already refused by the resolve-and-contain checks;
those tests pin that. The rest cover what treating junctions as plain
directories got wrong: writes through a junction inside the workspace were
allowed where a symlink is refused, and listing, search, the repository
scanner and the benchmark state capture descended into junctions, so a
junction back to the root repeated every file up to the path length limit.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from forge.agent.coding_benchmark import _state
from forge.context import WorkspacePathError
from forge.context.checkpoint import CheckpointManager
from forge.context.workspace import Workspace
from forge.intelligence.scanner import RepoScanner

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="directory junctions are Windows-only")

TOKEN = "JUNCTION-CANARY-7f3c"


def _junction(link: Path, target: Path) -> None:
    import _winapi  # what `mklink /J` does; no privilege needed, unlike symlinks

    _winapi.CreateJunction(str(target), str(link))
    assert link.is_junction() and not link.is_symlink()


@pytest.fixture
def layout(tmp_path: Path) -> tuple[Path, Path]:
    root, outside = tmp_path / "workspace", tmp_path / "outside"
    (root / "src").mkdir(parents=True)
    (root / ".git").mkdir()
    outside.mkdir()
    (root / "src" / "app.py").write_text("def app(): pass\n", encoding="utf-8")
    (root / ".git" / "config").write_text(f"[core]\n# {TOKEN}\n", encoding="utf-8")
    (outside / "secret.txt").write_text(TOKEN, encoding="utf-8")
    return root, outside


def _approve(_proposal) -> bool:
    return True


# --- already refused: junctions out of the workspace or into excluded paths ---------


def test_reading_through_a_junction_to_outside_is_refused(layout) -> None:
    root, outside = layout
    _junction(root / "out", outside)

    with pytest.raises(WorkspacePathError):
        Workspace(root).read_text("out/secret.txt")


@pytest.mark.parametrize("name", ["secret.txt", "new.txt"])
def test_writing_through_a_junction_to_outside_is_refused(layout, name: str) -> None:
    root, outside = layout
    _junction(root / "out", outside)

    with pytest.raises(WorkspacePathError):
        Workspace(root).write_text(f"out/{name}", "overwritten", approve=_approve)

    assert sorted(path.name for path in outside.iterdir()) == ["secret.txt"]
    assert (outside / "secret.txt").read_text(encoding="utf-8") == TOKEN


def test_a_junction_to_an_excluded_directory_is_refused(layout) -> None:
    root, _ = layout
    _junction(root / "gitalias", root / ".git")
    workspace = Workspace(root)

    with pytest.raises(WorkspacePathError):
        workspace.read_text("gitalias/config")
    with pytest.raises(WorkspacePathError):
        workspace.write_text("gitalias/hooks-pre-commit", "evil", approve=_approve)
    assert sorted(path.name for path in (root / ".git").iterdir()) == ["config"]


# --- fixed: junctions are links, as symlinks are ------------------------------------


def test_writing_through_a_junction_inside_the_workspace_is_refused_like_a_symlink(layout) -> None:
    root, _ = layout
    _junction(root / "alias", root / "src")

    with pytest.raises(WorkspacePathError, match="junctions"):
        Workspace(root).write_text("alias/new.py", "x = 1\n", approve=_approve)
    assert not (root / "src" / "new.py").exists()


def test_reading_through_a_junction_inside_the_workspace_still_works_like_a_symlink(layout) -> None:
    root, _ = layout
    _junction(root / "alias", root / "src")

    assert Workspace(root).read_text("alias/app.py") == (root / "src" / "app.py").read_bytes().decode("utf-8")


def test_listing_and_search_do_not_descend_into_junctions(layout) -> None:
    root, outside = layout
    _junction(root / "out", outside)
    _junction(root / "src" / "loop", root)  # back to the root
    workspace = Workspace(root)

    started = time.monotonic()
    listed = workspace.list_files("**/*")
    found = workspace.search_text("def app")
    outside_search = workspace.search_text(TOKEN)

    assert listed.paths == ["src/app.py"]
    assert [match.path for match in found.matches] == ["src/app.py"]
    assert outside_search.matches == []
    assert time.monotonic() - started < 5.0


def test_the_repository_scanner_does_not_descend_into_junctions(layout) -> None:
    root, outside = layout
    _junction(root / "out", outside)
    _junction(root / "src" / "loop", root)

    inventory = RepoScanner(root).scan()

    assert [scanned.relative_path for scanned in inventory.files] == ["src/app.py"]


def test_checkpoints_refuse_a_path_through_a_junction(layout) -> None:
    root, _ = layout
    _junction(root / "alias", root / "src")

    with pytest.raises(WorkspacePathError, match="Symlink rejected"):
        CheckpointManager(root).record_pre_change("task-1", "alias/app.py", "def app(): pass\n")


def test_benchmark_state_records_a_junction_without_reading_its_target(layout) -> None:
    root, outside = layout
    _junction(root / "out", outside)

    state = _state(root)

    assert set(state) == {".git/config", "out", "src/app.py"}
    assert state["out"].startswith("\0symlink-sha256:")
    assert all(TOKEN not in content for path, content in state.items() if path != ".git/config")
