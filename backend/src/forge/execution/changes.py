"""Post-run change summary (design §4.9).

A snapshot of the workspace before and after each command shows what it
added, modified and deleted, and any new link that points outside the
workspace. It makes command changes visible; it does not undo them.

What is compared: path, size and modification time of each file, without
reading contents. A rewrite that keeps the same size within the file
system's timestamp resolution is missed. Directories Forge never reads
(``.git``, ``.forge``, ``node_modules``, ``.venv``, ...) and credential
directories and files are not walked or reported: credential paths stay out
of what the model sees, as they do for every other workspace tool. On the
host backend, changes outside the workspace are not seen at all.

A link is flagged in ``outside_links`` when its target resolves outside the
workspace, or cannot be checked: on Windows, a link a Docker Desktop
container made is a WSL reparse point whose target Windows cannot read, so
every such new link is flagged, including one that points inside.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from forge.context.workspace import is_ignored_directory_name, is_link, is_sensitive_directory_name, is_sensitive_file_name
from forge.execution.models import ChangeSummary

MAX_SNAPSHOT_ENTRIES = 100_000
MAX_LISTED_PATHS = 200
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
# A symlink made by a Linux process in a WSL2-backed bind mount, which is how
# one made inside a Docker Desktop container appears on Windows. Python sees
# neither a symlink nor a junction, and Windows programs cannot open it.
_IO_REPARSE_TAG_LX_SYMLINK = 0xA000001D


@dataclass(frozen=True)
class _File:
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class _Link:
    target: str
    outside: bool


Snapshot = dict[str, "_File | _Link"]


class SnapshotError(Exception):
    """The workspace could not be snapshotted; the reason is shown as is."""


def snapshot(workspace_root: Path, *, max_entries: int | None = None) -> Snapshot:
    """Files and links in the workspace, by workspace-relative POSIX path.

    Links are recorded, never followed. Raises SnapshotError when the tree
    is larger than ``max_entries`` or a directory cannot be read.
    """
    if max_entries is None:
        max_entries = MAX_SNAPSHOT_ENTRIES
    entries: Snapshot = {}
    visited = 0
    stack = [workspace_root]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as iterator:
                children = list(iterator)
        except OSError as exc:
            raise SnapshotError(f"a directory could not be read ({type(exc).__name__})") from exc
        for entry in children:
            visited += 1
            if visited > max_entries:
                raise SnapshotError(f"the workspace has more than {max_entries} entries outside ignored directories")
            path = Path(entry.path)
            relative = path.relative_to(workspace_root).as_posix()
            try:
                if is_link(path):
                    entries[relative] = _link(path, workspace_root)
                    continue
                if _is_wsl_link(entry):
                    # Its target cannot be read here, so it cannot be shown to
                    # stay inside: flagged, conservatively, as pointing outside.
                    entries[relative] = _Link("(WSL link, target not readable on Windows)", outside=True)
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if not (is_ignored_directory_name(entry.name) or is_sensitive_directory_name(entry.name)):
                        stack.append(path)
                    continue
                if is_sensitive_file_name(entry.name):
                    continue
                stat = entry.stat(follow_symlinks=False)
            except OSError:
                # Gone between listing and stat, or unreadable: not recorded.
                continue
            entries[relative] = _File(stat.st_size, stat.st_mtime_ns)
    return entries


def _is_wsl_link(entry: os.DirEntry[str]) -> bool:
    if os.name != "nt":
        return False
    attributes = entry.stat(follow_symlinks=False).st_file_attributes
    if not attributes & _FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    return os.lstat(entry.path).st_reparse_tag == _IO_REPARSE_TAG_LX_SYMLINK


def _link(path: Path, workspace_root: Path) -> _Link:
    try:
        target = os.readlink(path)
    except OSError:
        target = ""
    try:
        resolved = path.resolve(strict=False)
        outside = not resolved.is_relative_to(workspace_root)
    except (OSError, RuntimeError):
        # A link loop, or a target that cannot be resolved: treat as outside.
        outside = True
    return _Link(target, outside)


def compare(before: Snapshot, after: Snapshot, *, max_listed: int = MAX_LISTED_PATHS) -> ChangeSummary:
    added = sorted(after.keys() - before.keys())
    deleted = sorted(before.keys() - after.keys())
    modified = sorted(path for path in before.keys() & after.keys() if before[path] != after[path])
    outside_links = sorted(
        path for path, entry in after.items()
        if isinstance(entry, _Link) and entry.outside and before.get(path) != entry
    )
    budget = max_listed
    listed: list[list[str]] = []
    for paths in (added, modified, deleted):
        listed.append(paths[:budget])
        budget -= len(listed[-1])
    return ChangeSummary(
        added=tuple(listed[0]),
        modified=tuple(listed[1]),
        deleted=tuple(listed[2]),
        added_count=len(added),
        modified_count=len(modified),
        deleted_count=len(deleted),
        truncated=len(added) + len(modified) + len(deleted) > max_listed,
        outside_links=tuple(outside_links[:max_listed]),
    )


def describe(summary: ChangeSummary, *, max_chars: int = 1500) -> str:
    """Plain text for the CLI and the model, at most ``max_chars`` long."""
    if not summary.available:
        return f"Workspace changes: unknown ({summary.reason})."
    if not summary.changed_count:
        return "Workspace changes: none detected."
    text = (
        f"Workspace changes: {summary.added_count} added, {summary.modified_count} modified, "
        f"{summary.deleted_count} deleted (not checkpointed)."
    )
    if summary.outside_links:
        warning = (
            "Warning: new links that point outside the workspace or cannot be checked: "
            + ", ".join(summary.outside_links)
        )
        limit = max_chars // 2
        text += "\n" + (warning if len(warning) <= limit else warning[: limit - 3] + "...")
    lines = [f"  A {p}" for p in summary.added] + [f"  M {p}" for p in summary.modified]
    lines += [f"  D {p}" for p in summary.deleted]
    shown = 0
    for line in lines:
        # Keep room for the omission note.
        if len(text) + 1 + len(line) > max_chars - 40:
            break
        text += "\n" + line
        shown += 1
    if shown < summary.changed_count:
        text += f"\n  ... {summary.changed_count - shown} more not shown"
    return text
