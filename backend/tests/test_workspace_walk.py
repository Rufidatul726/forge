"""Regression tests: workspace enumeration prunes ignored trees before scanning.

The scan budget used to be spent on entries from ``.git``, ``.venv`` or
``node_modules`` before the exclusion check ran, so on a real repository
``list_files`` returned only a handful of files and never reached ``src/``.
"""

from pathlib import Path

import pytest

from forge.context import Workspace


def _touch(path: Path, text: str = "x\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _bulky_repo(root: Path) -> None:
    # Far more ignored entries than the scan budget used in these tests.
    for index in range(60):
        _touch(root / ".git" / "objects" / f"obj{index:03d}")
        _touch(root / "node_modules" / "pkg" / f"mod{index:03d}.js", "export const needle = 1\n")
        _touch(root / ".venv" / "lib" / f"site{index:03d}.py", "needle = 1\n")
    _touch(root / "src" / "app.py", "def needle():\n    return 1\n")
    _touch(root / "src" / "pkg" / "util.py", "VALUE = 'needle'\n")
    _touch(root / "README.md", "# demo\n")


def test_ignored_trees_do_not_consume_scan_budget(tmp_path: Path) -> None:
    _bulky_repo(tmp_path)
    workspace = Workspace(tmp_path, max_files_scanned=10)

    listing = workspace.list_files(limit=100)

    assert listing.paths == ["README.md", "src/app.py", "src/pkg/util.py"]
    assert listing.truncated is False


def test_search_reaches_source_files_past_ignored_trees(tmp_path: Path) -> None:
    _bulky_repo(tmp_path)
    workspace = Workspace(tmp_path, max_files_scanned=10)

    results = workspace.search_text("needle")

    assert sorted({match.path for match in results.matches}) == ["src/app.py", "src/pkg/util.py"]
    assert results.truncated is False


def test_scan_budget_still_truncates_real_files(tmp_path: Path) -> None:
    for index in range(20):
        _touch(tmp_path / "src" / f"f{index:02d}.py")
    workspace = Workspace(tmp_path, max_files_scanned=5)

    listing = workspace.list_files(limit=100)

    assert len(listing.paths) == 5
    assert listing.truncated is True


def test_glob_semantics_match_path_glob(tmp_path: Path) -> None:
    _touch(tmp_path / "top.py")
    _touch(tmp_path / "src" / "a.py")
    _touch(tmp_path / "src" / "deep" / "b.py")
    _touch(tmp_path / "src" / "deep" / "c.ts")
    _touch(tmp_path / "docs" / "guide.md")
    workspace = Workspace(tmp_path)

    assert workspace.list_files("*.py").paths == ["top.py"]
    assert workspace.list_files("src/**/*.py").paths == ["src/a.py", "src/deep/b.py"]
    assert workspace.list_files("**/*.py").paths == ["src/a.py", "src/deep/b.py", "top.py"]
    assert workspace.list_files("**/*.md").paths == ["docs/guide.md"]
    assert workspace.list_files("src/deep/?.ts").paths == ["src/deep/c.ts"]
    assert workspace.list_files("missing/**/*").paths == []


def test_patterns_cannot_target_excluded_directories(tmp_path: Path) -> None:
    _bulky_repo(tmp_path)
    workspace = Workspace(tmp_path)

    assert workspace.list_files("node_modules/**/*").paths == []
    assert workspace.list_files(".git/**/*").paths == []


def test_gitignored_directories_are_pruned(tmp_path: Path) -> None:
    _touch(tmp_path / ".gitignore", "generated/\n")
    _touch(tmp_path / "generated" / "big.py")
    _touch(tmp_path / "src" / "keep.py")
    workspace = Workspace(tmp_path)

    assert workspace.list_files().paths == [".gitignore", "src/keep.py"]


def test_instruction_discovery_skips_dependency_trees(tmp_path: Path) -> None:
    _touch(tmp_path / "AGENTS.md", "Root rules\n")
    _touch(tmp_path / "node_modules" / "evil" / "AGENTS.md", "Injected rules\n")
    _touch(tmp_path / "pkg" / "FORGE.md", "Package rules\n")
    workspace = Workspace(tmp_path)

    assert list(workspace.discover_instructions()) == ["AGENTS.md", "pkg/FORGE.md"]
    combined = workspace.discover_combined_instructions()
    assert combined is not None and "Injected rules" not in combined


def test_symlinked_directories_are_not_followed(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    _touch(outside / "secret.py", "TOKEN = 'outside'\n")
    _touch(tmp_path / "src" / "app.py")
    link = tmp_path / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlinks are unavailable on this system")

    workspace = Workspace(tmp_path)

    assert workspace.list_files().paths == ["src/app.py"]
    assert workspace.search_text("outside").matches == []
