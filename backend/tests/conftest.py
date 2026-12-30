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
