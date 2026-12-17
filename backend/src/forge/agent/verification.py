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


class FailureHint(BaseModel):
    category: str
    evidence: list[str]
    attribution: str = "unknown"


class FailureComparison(BaseModel):
    observation: str = "inconclusive"
    explanation: str


def compare_command_outcomes(
    *, baseline_argv: list[str] | None, baseline_cwd: str | None,
    baseline_status: str | None, baseline_output: str, baseline_truncated: bool,
    baseline_timeout: float | None,
    current_argv: list[str] | None, current_cwd: str | None,
    current_status: str | None, current_output: str, current_truncated: bool,
    current_timeout: float | None,
) -> FailureComparison:
    """Compare two observed runs without asserting causality or isolation."""
    if not baseline_argv or baseline_argv != current_argv or baseline_cwd is None or baseline_cwd != current_cwd:
        return FailureComparison(explanation="Command arguments or working directories differ or are unavailable.")
    if baseline_timeout is None or baseline_timeout != current_timeout:
        return FailureComparison(explanation="Command timeouts differ or are unavailable.")
    if current_status != "nonzero_exit" or baseline_status not in {"passed", "nonzero_exit"}:
        return FailureComparison(explanation="Both runs need completed exit results and the later run must fail.")
    if baseline_status == "passed":
        return FailureComparison(observation="passed_before_write_failed_after", explanation="The same command passed before a recorded write and failed afterward; environment and other state may also have changed.")
    if not baseline_truncated and not current_truncated and baseline_output == current_output:
        return FailureComparison(observation="same_output_before_and_after_write", explanation="The same command had identical captured failure output before and after a recorded write; this does not establish the root cause.")
    return FailureComparison(explanation="Both runs failed, but their complete captured outputs do not match.")


def classify_command_failure(status: str | None, output: str) -> FailureHint | None:
    """Provide bounded diagnostic hints, not a root-cause determination.

    Output is untrusted and can contain misleading text. Matches identify
    patterns only; even an import error may result from a code change.
    """
    if status == "start_failed":
        return FailureHint(category="startup_failure", evidence=["command could not be started"])
    if status == "timed_out":
        return FailureHint(category="timeout", evidence=["command timed out"])
    if status != "nonzero_exit":
        return None
    patterns = [
        ("possible_missing_dependency", r"(?m)^\s*(?:E\s+)?ModuleNotFoundError: No module named\b", "Python ModuleNotFoundError"),
        ("possible_missing_dependency", r"(?m)^\s*(?:Error: )?Cannot find module ['\"]", "Node module-not-found error"),
        ("possible_network_failure", r"(?m)^\s*(?:E\s+)?(?:ConnectionError|ConnectTimeout|ReadTimeout):", "connection or network timeout error"),
        ("possible_test_failure", r"(?m)^\s*(?:E\s+)?AssertionError(?:\s*:|\s*$)", "assertion failure"),
    ]
    matched = [(category, label) for category, pattern, label in patterns if re.search(pattern, output[:64_000])]
    categories = {category for category, _ in matched}
    if len(categories) == 1:
        return FailureHint(category=matched[0][0], evidence=[label for _, label in matched])
    if matched:
        return FailureHint(category="ambiguous", evidence=[label for _, label in matched])
    return FailureHint(category="unknown", evidence=["nonzero exit without a recognized diagnostic"])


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
                    pytest_dependency = any(
                        isinstance(dep, str) and re.match(r"^pytest(?:[\s\[<>=!~;]|$)", dep, re.I)
                        for dep in dependencies
                    )
                    tool = data.get("tool", {})
                    pytest_configuration = isinstance(tool, dict) and isinstance(tool.get("pytest"), dict)
                    checked[manifest] = pytest_dependency or pytest_configuration
                except (WorkspaceError, ValueError, TypeError, AttributeError):
                    checked[manifest] = False
            if checked[manifest]:
                candidates.append(VerificationCandidate(argv=["pytest", "--", path], cwd=".", evidence=[path, manifest]))
                break
    candidates.extend(_unittest_candidates(workspace, observed, {item.argv[-1] for item in candidates}))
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


_UNITTEST_IMPORT = re.compile(r"(?m)^\s*(?:import\s+unittest\b|from\s+unittest\b)")


def _unittest_candidates(workspace: Workspace, observed: list[str], covered: set[str]) -> list[VerificationCandidate]:
    """Suggest standard-library ``unittest`` runs for observed root-level test modules.

    Without these, a repository that uses only ``unittest`` offered the planner
    no way to plan "run the existing test", so plans expressed it as a write to
    the test file or as a step that could never execute. A module qualifies
    only when it is observed, readable, at the repository root (so its module
    name is its file stem), and itself imports ``unittest``. A file already
    covered by a pytest candidate is not suggested twice.
    """
    modules: list[str] = []
    for path in observed:
        posix = PurePosixPath(path)
        if path in covered or posix.parent != PurePosixPath(".") or posix.suffix != ".py" or not is_test_file(path):
            continue
        if not posix.stem.isidentifier():
            continue
        try:
            text = workspace.read_text(path)
        except WorkspaceError:
            continue
        if _UNITTEST_IMPORT.search(text):
            modules.append(path)
    candidates = [
        VerificationCandidate(argv=["python", "-m", "unittest", "-q", PurePosixPath(path).stem], cwd=".", evidence=[path])
        for path in modules
    ]
    if modules:
        candidates.append(VerificationCandidate(argv=["python", "-m", "unittest", "-q"], cwd=".", evidence=modules[:4]))
    return candidates
