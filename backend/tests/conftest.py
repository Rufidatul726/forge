import pytest

from forge.context.checkpoint import CHECKPOINT_KEY_ENV


@pytest.fixture(autouse=True)
def isolated_checkpoint_key(tmp_path_factory, monkeypatch):
    """Keep checkpoint signing keys out of the real home directory during tests."""
    key_file = tmp_path_factory.mktemp("forge-home") / "checkpoint.key"
    monkeypatch.setenv(CHECKPOINT_KEY_ENV, str(key_file))
    return key_file
