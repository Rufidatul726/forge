import pytest

from forge.context.checkpoint import CHECKPOINT_KEY_ENV


@pytest.fixture(autouse=True)
def isolated_checkpoint_key(tmp_path_factory, monkeypatch):
    """Keep checkpoint signing keys out of the real home directory during tests."""
    key_file = tmp_path_factory.mktemp("forge-home") / "checkpoint.key"
    monkeypatch.setenv(CHECKPOINT_KEY_ENV, str(key_file))
    return key_file


@pytest.fixture(autouse=True)
def isolated_execution_config(tmp_path_factory, monkeypatch):
    """Keep a developer's ~/.forge/config.json backend choice out of tests."""
    path = tmp_path_factory.mktemp("forge-global") / "config.json"
    monkeypatch.setattr("forge.execution.selection.default_global_config_path", lambda: path)
    return path


@pytest.fixture(autouse=True)
def isolated_sandbox_owner(tmp_path_factory, monkeypatch):
    """Keep the sandbox owner ID out of the real ~/.forge during tests."""
    path = tmp_path_factory.mktemp("forge-owner") / "sandbox-owner"
    monkeypatch.setattr("forge.execution.docker_sandbox.default_owner_path", lambda: path)
    return path
