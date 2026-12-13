import json

from forge.agent.verification import classify_command_failure, suggest_verification
from forge.context import Workspace


def test_python_suggestions_require_observed_test_and_declared_pytest(tmp_path):
    backend = tmp_path / "backend"
    tests = backend / "tests"
    tests.mkdir(parents=True)
    (backend / "pyproject.toml").write_text('[project.optional-dependencies]\ndev = ["pytest>=8"]\n', encoding="utf-8")
    (tests / "test_existing.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    workspace = Workspace(tmp_path)

    assert suggest_verification(workspace, ["backend/src/app.py"]) == []
    candidates = suggest_verification(workspace, ["backend/tests/test_existing.py"])
    assert len(candidates) == 1
    assert candidates[0].argv == ["pytest", "--", "backend/tests/test_existing.py"]
    assert candidates[0].evidence == ["backend/tests/test_existing.py", "backend/pyproject.toml"]
    assert candidates[0].cwd == "."


def test_python_suggestions_recognize_pytest_pyproject_configuration(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8"
    )
    (tmp_path / "test_existing.py").write_text("def test_ok(): pass\n", encoding="utf-8")

    candidates = suggest_verification(Workspace(tmp_path), ["test_existing.py"])

    assert len(candidates) == 1
    assert candidates[0].argv == ["pytest", "--", "test_existing.py"]


def test_no_invented_framework_or_package_manager(tmp_path):
    (tmp_path / "test_example.py").write_text("def test_ok(): pass", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["hypothesis"]\n', encoding="utf-8")
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": "vitest run"}}), encoding="utf-8")
    workspace = Workspace(tmp_path)
    assert suggest_verification(workspace, ["test_example.py", "package.json"]) == []


def test_npm_requires_observed_lockfile_and_existing_script(tmp_path):
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "package.json").write_text(json.dumps({"scripts": {"test": "vitest run"}}), encoding="utf-8")
    (frontend / "package-lock.json").write_text("{}", encoding="utf-8")
    workspace = Workspace(tmp_path)
    candidates = suggest_verification(workspace, ["frontend/package.json", "frontend/package-lock.json"])
    assert len(candidates) == 1
    assert candidates[0].argv == ["npm", "run", "test"]
    assert candidates[0].cwd == "frontend"


def test_malformed_manifest_is_not_a_suggestion(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[invalid", encoding="utf-8")
    (tmp_path / "test_example.py").write_text("pass", encoding="utf-8")
    assert suggest_verification(Workspace(tmp_path), ["test_example.py"]) == []


def test_unreadable_or_absent_observed_files_do_not_produce_suggestions(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["pytest"]\n', encoding="utf-8")
    assert suggest_verification(Workspace(tmp_path), ["test_missing.py"]) == []


def test_failure_hints_preserve_uncertainty_and_distinguish_outcomes():
    dependency = classify_command_failure("nonzero_exit", "stderr:\nModuleNotFoundError: No module named 'example'\n")
    assert dependency.category == "possible_missing_dependency"
    assert dependency.attribution == "unknown"
    assert dependency.evidence == ["Python ModuleNotFoundError"]
    assert classify_command_failure("nonzero_exit", "E   AssertionError: unexpected result").category == "possible_test_failure"
    assert classify_command_failure("nonzero_exit", "ConnectionError: connection refused").category == "possible_network_failure"
    assert classify_command_failure("nonzero_exit", "an unrelated assertionerror: text").category == "unknown"
    ambiguous = classify_command_failure("nonzero_exit", "ModuleNotFoundError: No module named 'x'\nAssertionError: fail")
    assert ambiguous.category == "ambiguous" and ambiguous.attribution == "unknown"
    assert classify_command_failure("start_failed", "").category == "startup_failure"
    assert classify_command_failure("timed_out", "").category == "timeout"
    assert classify_command_failure("approval_denied", "ModuleNotFoundError: No module named 'x'") is None
    assert classify_command_failure("passed", "AssertionError: this is example text") is None
