"""Regression tests for L-1 (/metrics was public) and L-3 (a command could
resolve to an executable planted in the current folder).
"""

import asyncio
import os
import stat
import sys
from pathlib import Path

import httpx
import pytest

from forge.api.main import create_app
from forge.config import ForgeSettings
from forge.execution.commands import CommandRunner, find_on_path

API_KEY = "a" * 40
METRICS_TOKEN = "m" * 40

# --- L-1: /metrics requires authentication ----------------------------------------


def _get(settings: ForgeSettings, path: str, token: str | None = None) -> httpx.Response:
    app = create_app(settings)

    async def send() -> httpx.Response:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.get(path, headers=headers)

    return asyncio.run(send())


def _settings(tmp_path: Path, **overrides) -> ForgeSettings:
    return ForgeSettings(_env_file=None, forge_api_key=API_KEY, agent_workspace_root=tmp_path, **overrides)


@pytest.mark.parametrize("token", [None, "wrong-" + "x" * 40])
def test_metrics_reject_missing_or_wrong_credentials(tmp_path: Path, token: str | None) -> None:
    response = _get(_settings(tmp_path, metrics_token=METRICS_TOKEN), "/api/v1/metrics", token)

    assert response.status_code == 401
    assert "forge_instance_info" not in response.text


def test_metrics_are_not_public_when_no_authentication_is_configured() -> None:
    response = _get(ForgeSettings(_env_file=None), "/api/v1/metrics")

    assert response.status_code == 503
    assert "forge_instance_info" not in response.text


@pytest.mark.parametrize("token", [METRICS_TOKEN, API_KEY])
def test_metrics_accept_the_scrape_token_or_the_api_key(tmp_path: Path, token: str) -> None:
    response = _get(_settings(tmp_path, metrics_token=METRICS_TOKEN), "/api/v1/metrics", token)

    assert response.status_code == 200
    assert "forge_instance_info" in response.text


def test_scrape_token_grants_nothing_else(tmp_path: Path) -> None:
    response = _get(_settings(tmp_path, metrics_token=METRICS_TOKEN), "/api/v1/sessions", METRICS_TOKEN)

    assert response.status_code == 401


def test_short_metrics_token_is_rejected() -> None:
    with pytest.raises(ValueError, match="METRICS_TOKEN"):
        ForgeSettings(_env_file=None, metrics_token="too-short")


# --- L-3: executables come only from absolute PATH directories ---------------------


def _fake_executable(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        path = directory / f"{name}.bat"
        path.write_text("@echo off\r\n", encoding="utf-8")
    else:
        path = directory / name
        path.write_text("#!/bin/sh\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    """A trusted tool directory, and a repository with a planted executable as cwd."""
    trusted = tmp_path / "tools"
    repo = tmp_path / "repo"
    _fake_executable(trusted, "git")
    _fake_executable(repo, "git")
    monkeypatch.chdir(repo)
    return trusted, repo


def test_relative_path_entries_are_ignored(dirs, monkeypatch) -> None:
    trusted, repo = dirs
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", str(trusted)]))

    found = find_on_path("git", exclude=(Path.cwd(),))

    assert found is not None and found.parent.resolve() == trusted.resolve()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows searches the current folder implicitly")
def test_current_folder_is_not_searched_implicitly_on_windows(dirs, monkeypatch) -> None:
    trusted, repo = dirs
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.setenv("PATH", str(trusted))

    found = find_on_path("git", exclude=(Path.cwd(),))

    assert found is not None and found.parent.resolve() == trusted.resolve()


def test_excluded_directory_on_path_is_skipped(dirs, monkeypatch) -> None:
    trusted, repo = dirs
    monkeypatch.setenv("PATH", os.pathsep.join([str(repo), str(trusted)]))

    found = find_on_path("git", exclude=(repo,))

    assert found is not None and found.parent.resolve() == trusted.resolve()


def test_missing_executable_returns_none(dirs, monkeypatch) -> None:
    trusted, _ = dirs
    monkeypatch.setenv("PATH", str(trusted))

    assert find_on_path("definitely-not-installed-tool") is None


def test_command_runner_never_resolves_into_the_workspace(dirs, monkeypatch) -> None:
    trusted, repo = dirs
    # The workspace itself is on PATH, first, as an absolute entry.
    monkeypatch.setenv("PATH", os.pathsep.join([str(repo), str(trusted)]))

    runner = CommandRunner(repo)
    resolved = runner.backend.locate("git", runner.workspace_root)

    assert Path(resolved).parent == trusted.resolve()
