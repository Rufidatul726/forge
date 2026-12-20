"""Regression tests (L-7): errors that used to be swallowed silently are logged.

An unreadable .gitignore used to be skipped without a trace, so files it was
meant to hide could reach model context with nothing in the logs to say why.
"""

import logging
from pathlib import Path

from forge.context.workspace import Workspace


def test_unreadable_gitignore_is_reported(tmp_path: Path, caplog) -> None:
    (tmp_path / ".gitignore").write_bytes(b"secret.txt\n\xff\xfe not utf-8\n")
    nested = tmp_path / "pkg"
    nested.mkdir()
    (nested / ".gitignore").write_bytes(b"\xff\xfe")
    (tmp_path / "main.py").write_text("print('hi')\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="forge.context"):
        Workspace(tmp_path)

    messages = [record.getMessage() for record in caplog.records]
    assert any("Could not read .gitignore" in message for message in messages)
    assert any("pkg/.gitignore" in message for message in messages)
    # The log names the problem, never the file's contents.
    assert not any("secret.txt" in message for message in messages)


def test_readable_gitignore_logs_nothing(tmp_path: Path, caplog) -> None:
    (tmp_path / ".gitignore").write_text("build/\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="forge.context"):
        Workspace(tmp_path)

    assert not [record for record in caplog.records if record.name == "forge.context"]
