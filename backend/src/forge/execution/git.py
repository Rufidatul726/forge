"""Run git in an untrusted workspace without running repository-configured programs.

Git honours the repository's own ``.git/config``. Several settings there name
a program that ordinary read commands such as ``git diff`` run:
``core.fsmonitor``, ``filter.<driver>.clean/smudge/process`` (selected by
``.gitattributes``), ``diff.external``, ``diff.<driver>.command`` and
``diff.<driver>.textconv``. A partial clone can also fetch missing objects
lazily, which runs transport settings such as ``core.sshCommand``. A workspace
is untrusted, so Forge's own git calls must not let it choose a program.

This module does not make git safe in general. It covers the read-only
commands Forge runs itself. Commands that a user approves through
``run_command`` still run git with the repository's configuration.
"""

import os
import subprocess
from pathlib import Path

from forge.execution.commands import find_on_path

GIT_TIMEOUT_SECONDS = 30.0
# Scopes whose configuration the user or administrator set outside the
# workspace. Everything else (local, worktree, included files, command)
# may come from the repository.
_TRUSTED_SCOPES = frozenset({"system", "global"})
_FILTER_PROGRAM_KEYS = ("clean", "smudge", "process")


class GitUnavailableError(Exception):
    """Git could not be found or did not complete."""


def resolve_git(workspace_root: Path) -> Path:
    """Find git on absolute PATH entries, never in the workspace or current folder."""
    executable = find_on_path("git", exclude=(Path.cwd(), workspace_root))
    if executable is None:
        raise GitUnavailableError("git was not found on PATH")
    return executable.resolve()


def _environment() -> dict[str, str]:
    environment = dict(os.environ)
    # Lazy fetches in a partial clone run repository transport settings.
    # Git versions before 2.44 ignore this variable.
    environment["GIT_NO_LAZY_FETCH"] = "1"
    environment["GIT_TERMINAL_PROMPT"] = "0"
    environment["GIT_OPTIONAL_LOCKS"] = "0"
    return environment


def _run(git: Path, root: Path, arguments: list[str], timeout: float) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            [str(git), *arguments],
            cwd=root,
            env=_environment(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitUnavailableError(f"git did not complete: {type(exc).__name__}") from exc


def untrusted_filter_drivers(git: Path, root: Path, *, timeout: float = GIT_TIMEOUT_SECONDS) -> set[str]:
    """Names of filter drivers that configuration outside the user's control defines.

    ``git config --list`` reads configuration only; it does not refresh the
    index, so it runs neither the fsmonitor nor any filter.
    """
    result = _run(
        git,
        root,
        ["-c", "core.fsmonitor=false", "config", "--list", "--show-scope", "-z"],
        timeout,
    )
    if result.returncode != 0:
        raise GitUnavailableError("git configuration could not be listed")
    fields = result.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    drivers: set[str] = set()
    # Each entry is "scope\0key\nvalue\0"; a valueless key has no newline.
    for scope, entry in zip(fields[0::2], fields[1::2]):
        if scope in _TRUSTED_SCOPES:
            continue
        key = entry.partition("\n")[0]
        section, _, rest = key.partition(".")
        driver, _, variable = rest.rpartition(".")
        if section.casefold() == "filter" and driver and variable.casefold() in _FILTER_PROGRAM_KEYS:
            drivers.add(driver)
    return drivers


def hardened_options(drivers: set[str]) -> list[str]:
    """Global git options that stop repository configuration from choosing programs.

    An empty filter program disables that filter. Filters defined in the
    user's global or system configuration (for example git-lfs) are kept.
    """
    options = ["-c", "core.fsmonitor=false"]
    for driver in sorted(drivers):
        for variable in _FILTER_PROGRAM_KEYS:
            options += ["-c", f"filter.{driver}.{variable}="]
    options.append("--no-pager")
    return options


def hardened_diff(root: Path, *, timeout: float = GIT_TIMEOUT_SECONDS) -> str:
    """Return ``git diff`` of unstaged changes without running repository programs."""
    git = resolve_git(root)
    options = hardened_options(untrusted_filter_drivers(git, root, timeout=timeout))
    result = _run(git, root, [*options, "diff", "--no-ext-diff", "--no-textconv"], timeout)
    if result.returncode != 0:
        raise GitUnavailableError("git diff failed")
    return result.stdout.decode("utf-8", errors="replace")
