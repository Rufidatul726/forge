"""Conservative verification suggestions based on observed repository files."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import PurePosixPath

from pydantic import BaseModel

from forge.context import Workspace, WorkspaceError
from forge.intelligence.scanner import is_test_file


class VerificationCandidate(BaseModel):
    argv: list[str]
    cwd: str
    evidence: list[str]
    expected: str = "Exit code 0"


def suggest_verification(workspace: Workspace, observed_paths: list[str]) -> list[VerificationCandidate]:
    """Suggest targeted tests only when their framework and files are observed.

    Suggestions do not run commands or determine whether the executable is
    installed. Test association is limited to files supplied in the context.
    """
    observed = sorted(set(path.replace("\\", "/") for path in observed_paths))
    candidates: list[VerificationCandidate] = []
    checked: dict[str, bool] = {}
    for path in observed:
        if not path.endswith(".py") or not is_test_file(path):
            continue
        try:
            workspace.read_text(path)
        except WorkspaceError:
            continue
        parent = PurePosixPath(path).parent
        for directory in (parent, *parent.parents):
            manifest = (directory / "pyproject.toml").as_posix()
            if manifest not in checked:
                try:
                    data = tomllib.loads(workspace.read_text(manifest))
                    project = data.get("project", {})
                    dependencies = list(project.get("dependencies", []))
                    for group in project.get("optional-dependencies", {}).values():
                        dependencies.extend(group if isinstance(group, list) else [])
                    checked[manifest] = any(
                        isinstance(dep, str) and re.match(r"^pytest(?:[\s\[<>=!~;]|$)", dep, re.I)
                        for dep in dependencies
                    )
                except (WorkspaceError, ValueError, TypeError, AttributeError):
                    checked[manifest] = False
            if checked[manifest]:
                candidates.append(VerificationCandidate(argv=["pytest", "--", path], cwd=".", evidence=[path, manifest]))
                break
    for path in observed:
        if not path.endswith("package.json"):
            continue
        directory = PurePosixPath(path).parent
        lock = (directory / "package-lock.json").as_posix()
        if lock not in observed:
            continue
        try:
            workspace.read_text(lock)
            package = json.loads(workspace.read_text(path))
            scripts = package.get("scripts", {})
            if isinstance(scripts, dict) and isinstance(scripts.get("test"), str) and scripts["test"].strip():
                candidates.append(VerificationCandidate(argv=["npm", "run", "test"], cwd=directory.as_posix(), evidence=[path, lock]))
        except (WorkspaceError, ValueError, AttributeError):
            continue
    return candidates[:10]
