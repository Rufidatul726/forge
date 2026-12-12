import json

from forge.agent.verification import suggest_verification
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
