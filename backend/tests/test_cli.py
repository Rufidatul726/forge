import re
import asyncio
import json

from forge.cli import app
from typer.testing import CliRunner
import pytest

runner = CliRunner()


@pytest.fixture(autouse=True)
def configured_ollama_model(monkeypatch):
    """Keep CLI mock tests independent of a developer's local model list."""
    monkeypatch.setenv("OLLAMA_MODEL", "test-ollama")


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "A model-agnostic" in result.stdout


def test_init_creates_instructions(tmp_path):
    result = runner.invoke(app, ["init", str(tmp_path)])
    assert result.exit_code == 0
    assert (tmp_path / "FORGE.md").exists()
    assert (tmp_path / ".forge").is_dir()


def test_prompt_runs_read_only_agent_task_and_persists_session(tmp_path, monkeypatch):
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")

    class FakeProvider:
        async def generate(self, payload):
            from forge.providers.models import GenerationResult

            assert payload.messages[0].role == "system"
            assert "main.py" in payload.messages[0].content
            return GenerationResult(
                model=payload.model,
                content="The repository has a main.py entry point.",
                done=True,
            )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: FakeProvider())
    result = runner.invoke(app, ["-p", "Explain this repository"])
    assert result.exit_code == 0
    assert "The repository has a main.py entry point." in result.stdout
    assert "Session:" in result.stdout


def test_prompt_provider_error_shows_status_without_upstream_body(tmp_path, monkeypatch):
    from forge.providers import ProviderRequestError

    class UnavailableProvider:
        async def generate(self, payload):
            raise ProviderRequestError(503)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: UnavailableProvider())
    result = runner.invoke(app, ["-p", "Explain this repository"])
    assert result.exit_code == 1
    assert "Provider HTTP status: 503" in result.stdout


def test_prompt_uses_configured_free_openrouter_model(tmp_path, monkeypatch):
    from forge.config import ForgeSettings
    from forge.providers.models import GenerationResult

    class FakeProvider:
        async def generate(self, payload):
            assert payload.model == "recursive/flint-v1.1:free"
            return GenerationResult(model=payload.model, content="ok", done=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "forge.cli.ForgeSettings",
        lambda: ForgeSettings(_env_file=None, default_model="openrouter"),
    )
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: FakeProvider())
    result = runner.invoke(app, ["--model", "openrouter", "-p", "Explain this repository"])
    assert result.exit_code == 0
    assert "ok" in result.stdout


def test_prompt_uses_configured_ollama_model(tmp_path, monkeypatch):
    from forge.config import ForgeSettings
    from forge.providers.models import GenerationResult

    class FakeProvider:
        async def generate(self, payload):
            assert payload.model == "qwen2.5-coder:1.5b"
            return GenerationResult(model=payload.model, content="ok", done=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "forge.cli.ForgeSettings",
        lambda: ForgeSettings(
            _env_file=None,
            default_model="ollama",
            ollama_model="qwen2.5-coder:1.5b",
        ),
    )
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: FakeProvider())
    result = runner.invoke(app, ["--model", "ollama", "-p", "Explain this repository"])
    assert result.exit_code == 0
    assert "ok" in result.stdout


def test_ollama_cli_model_is_discovered_when_not_configured(monkeypatch):
    from forge.cli import _resolve_cli_model_name
    from forge.config import ForgeSettings

    class FakeProvider:
        async def list_models(self):
            return ["local-coder:small", "local-coder:large"]

    monkeypatch.delenv("OLLAMA_MODEL")
    settings = ForgeSettings(_env_file=None, default_model="ollama")
    selected = asyncio.run(_resolve_cli_model_name("ollama", FakeProvider(), settings))
    assert selected == "local-coder:small"


def test_prompt_writes_repeatable_acceptance_record(tmp_path, monkeypatch):
    from forge.config import ForgeSettings
    from forge.providers.models import GenerationResult

    class FakeProvider:
        async def generate(self, payload):
            return GenerationResult(model=payload.model, content="Review complete.", done=True)

    record_path = tmp_path / "acceptance.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "forge.cli.ForgeSettings",
        lambda: ForgeSettings(_env_file=None, default_model="openrouter"),
    )
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: FakeProvider())
    result = runner.invoke(
        app,
        ["-p", "Explain this repository", "--acceptance-record", str(record_path)],
    )

    assert result.exit_code == 0
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["schema_version"] == 1
    assert record["task"]["prompt"] == "Explain this repository"
    assert record["task"]["provider"] == "openrouter"
    assert record["final_answer"] == "Review complete."
    assert "inspection_trace" in record
    assert "cache_decisions" in record
    assert record["manual_verification"]["status"] == "pending_human_review"


def test_prompt_shows_safe_provider_specific_hint(tmp_path, monkeypatch):
    from forge.providers import ProviderRequestError

    class RejectedProvider:
        async def generate(self, payload):
            raise ProviderRequestError(402, "openrouter")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: RejectedProvider())
    result = runner.invoke(app, ["-p", "Explain this repository"])
    assert result.exit_code == 1
    assert "account or API-key budget restriction" in result.stdout


def test_agent_prompt_runs_bounded_agent_loop(tmp_path, monkeypatch):
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")

    class FakeProvider:
        async def generate(self, payload):
            from forge.providers.models import GenerationResult

            return GenerationResult(
                model=payload.model,
                content="The repository entry point prints hello.",
                done=True,
            )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: FakeProvider())
    result = runner.invoke(app, ["-p", "Explain main.py", "--agent"])

    assert result.exit_code == 0
    assert "The repository entry point prints hello." in result.stdout
    assert "Session:" in result.stdout


def test_cli_plan_and_agent_flags_prohibit_mutations(tmp_path, monkeypatch):
    class MutatingProvider:
        def __init__(self):
            self.calls = 0

        async def generate(self, payload):
            self.calls += 1
            if self.calls == 1:
                from forge.providers.models import ProviderResponse, ToolCall

                return ProviderResponse(
                    model=payload.model,
                    content="",
                    tool_calls=[
                        ToolCall(
                            name="write_file",
                            arguments={"path": "forbidden.txt", "content": "mutated!"},
                        )
                    ],
                    done=True,
                )
            from forge.providers.models import ProviderResponse

            return ProviderResponse(
                model=payload.model,
                content="Plan mode prevented file mutation.",
                done=True,
            )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: MutatingProvider())
    result = runner.invoke(app, ["-p", "Create a file", "--agent", "--plan"])

    assert result.exit_code == 0
    assert not (tmp_path / "forbidden.txt").exists()
    assert "Apply this exact change?" not in result.stdout
    assert "Plan mode prevented file mutation." in result.stdout


def test_cli_invalid_policy_flag_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["-p", "Hi", "--agent", "--policy", "unknown_mode"])
    assert result.exit_code != 0
    assert "Invalid policy" in result.stdout or "Invalid value" in result.stdout



def test_diff_outside_repository(tmp_path):
    result = runner.invoke(app, ["diff", str(tmp_path)])
    assert result.exit_code == 1
    assert "Not a Git repository" in result.stdout


def test_models_lists_ollama_models_without_network(monkeypatch):
    class FakeProvider:
        async def list_models(self):
            return ["qwen2.5-coder:7b"]

    monkeypatch.setattr("forge.cli.get_provider", lambda name, settings: FakeProvider())
    result = runner.invoke(app, ["models"])

    assert result.exit_code == 0
    assert "Available" in result.stdout
    assert "qwen2.5-coder:7b" in result.stdout


def test_models_reports_ollama_errors(monkeypatch):
    from forge.providers import ProviderUnavailableError

    def unavailable_provider(name, settings):
        raise ProviderUnavailableError

    monkeypatch.setattr("forge.cli.get_provider", unavailable_provider)
    result = runner.invoke(app, ["models"])

    assert result.exit_code == 0
    assert "configured model provider is unavailable" in result.stdout
    assert "Unavailable" in result.stdout


def test_files_command_lists_workspace_files(tmp_path):
    (tmp_path / "main.py").write_text("print('hello')", encoding="utf-8")
    (tmp_path / ".env").write_text("secret", encoding="utf-8")

    result = runner.invoke(app, ["files", str(tmp_path)])

    assert result.exit_code == 0
    assert "main.py" in result.stdout
    assert ".env" not in result.stdout


def test_read_command_refuses_paths_outside_workspace(tmp_path):
    secret = tmp_path.parent / f"{tmp_path.name}-secret.txt"
    secret.write_text("not for the workspace", encoding="utf-8")

    result = runner.invoke(app, ["read", str(secret), "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "Could not read workspace file" in result.stdout
    assert "not for the workspace" not in result.stdout


def test_write_command_requires_and_honors_confirmation(tmp_path):
    target = tmp_path / "new.py"
    result = runner.invoke(
        app,
        ["write", "new.py", "--content", "print('hello')\n", "--workspace", str(tmp_path)],
        input="y\n",
    )

    assert result.exit_code == 0
    assert "Apply this exact change?" in result.stdout
    assert "Updated new.py" in result.stdout
    assert target.read_text(encoding="utf-8") == "print('hello')\n"


def test_write_command_decline_leaves_workspace_unchanged(tmp_path):
    target = tmp_path / "new.py"
    result = runner.invoke(
        app,
        ["write", "new.py", "--content", "print('hello')\n", "--workspace", str(tmp_path)],
        input="n\n",
    )

    assert result.exit_code == 1
    assert "Workspace write was not approved" in result.stdout
    assert not target.exists()


def test_write_command_rejects_missing_session_before_mutation(tmp_path):
    target = tmp_path / "new.py"
    result = runner.invoke(
        app,
        [
            "write",
            "new.py",
            "--content",
            "print('hello')\n",
            "--workspace",
            str(tmp_path),
            "--session",
            "a" * 32,
        ],
        input="y\n",
    )

    assert result.exit_code == 1
    assert "Session was not found" in result.stdout
    assert "Apply this exact change?" not in result.stdout
    assert not target.exists()


def test_write_command_records_approved_change_in_session(tmp_path):
    from forge.sessions import SessionStore

    store = SessionStore(tmp_path)
    session = store.create("Implementation")
    target = tmp_path / "new.py"
    result = runner.invoke(
        app,
        [
            "write",
            "new.py",
            "--content",
            "print('hello')\n",
            "--workspace",
            str(tmp_path),
            "--session",
            session.id,
        ],
        input="y\n",
    )

    assert result.exit_code == 0
    assert target.read_text(encoding="utf-8") == "print('hello')\n"
    restored = store.get(session.id)
    assert len(restored.outcomes) == 1
    assert restored.outcomes[0].kind == "workspace_write"
    assert restored.outcomes[0].payload["path"] == "new.py"
    assert restored.outcomes[0].payload["bytes_written"] == 15
    assert restored.outcomes[0].payload["previous_sha256"] is None
    assert restored.outcomes[0].payload["current_sha256"]


def test_write_command_rejects_sensitive_targets_without_prompt(tmp_path):
    result = runner.invoke(
        app,
        ["write", ".env.local", "--content", "TOKEN=secret", "--workspace", str(tmp_path)],
        input="y\n",
    )

    assert result.exit_code == 1
    assert "Apply this exact change?" not in result.stdout
    assert not (tmp_path / ".env.local").exists()


def test_search_command_reports_workspace_matches(tmp_path):
    (tmp_path / "main.py").write_text("forge is ready\n", encoding="utf-8")
    (tmp_path / ".env").write_text("forge secret\n", encoding="utf-8")

    result = runner.invoke(app, ["search", "forge", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "main.py:1: forge is ready" in result.stdout
    assert "forge secret" not in result.stdout


def test_run_command_shows_exact_proposal_and_requires_approval(tmp_path):
    marker = tmp_path / "ran.txt"
    code = f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"

    result = runner.invoke(
        app,
        ["run", "--workspace", str(tmp_path), "--", "python", "-c", code],
        input="y\n",
    )

    assert result.exit_code == 0
    assert "Command permission required" in result.stdout
    assert "Run this exact command?" in result.stdout
    # The host runner is not a sandbox, and the prompt must say so (M6.1).
    assert "Not sandboxed" in result.stdout
    assert result.stdout.index("Not sandboxed") < result.stdout.index("Run this exact command?")
    assert repr(code) in result.stdout.replace("\n", "")
    assert marker.read_text(encoding="utf-8") == "ran"


@pytest.mark.parametrize(("granted", "warned"), [("run_command", True), ("write_file", False)])
def test_autonomous_warning_says_commands_are_not_sandboxed(tmp_path, monkeypatch, granted, warned):
    from forge.providers import ProviderUnavailableError

    def unavailable_provider(name, settings):
        raise ProviderUnavailableError

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("forge.cli.get_provider", unavailable_provider)
    result = runner.invoke(app, ["-p", "Hi", "--agent", "--policy", "autonomous", "--allow-tool", granted])

    # The panel wraps its text inside box borders; compare the words only.
    text = " ".join(re.sub("[\u2500-\u257f]", " ", result.stdout).split())
    assert "WITHOUT asking for approval" in text
    assert ("Not sandboxed" in text) is warned


def test_run_command_defaults_to_denial_and_preserves_nonzero_exit(tmp_path):
    marker = tmp_path / "must-not-exist.txt"
    code = f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"
    declined = runner.invoke(
        app,
        ["run", "--workspace", str(tmp_path), "--", "python", "-c", code],
        input="n\n",
    )

    assert declined.exit_code == 1
    assert "Command was not run" in declined.stdout
    assert not marker.exists()

    nonzero = runner.invoke(
        app,
        [
            "run",
            "--workspace",
            str(tmp_path),
            "--",
            "python",
            "-c",
            "raise SystemExit(7)",
        ],
        input="y\n",
    )

    assert nonzero.exit_code == 7


def test_run_command_reports_timeout_with_timeout_exit_code(tmp_path):
    result = runner.invoke(
        app,
        [
            "run",
            "--workspace",
            str(tmp_path),
            "--timeout",
            "0.1",
            "--",
            "python",
            "-c",
            "import time; time.sleep(10)",
        ],
        input="y\n",
    )

    assert result.exit_code == 124
    assert "exceeded its timeout" in result.stdout


def test_session_commands_share_the_workspace_store(tmp_path):
    created = runner.invoke(
        app,
        ["sessions", "create", "--workspace", str(tmp_path), "--title", "Review"],
    )

    assert created.exit_code == 0
    session_id = created.stdout.split()[-1]
    listed = runner.invoke(app, ["sessions", "list", "--workspace", str(tmp_path)])
    deleted = runner.invoke(
        app,
        ["sessions", "delete", session_id, "--workspace", str(tmp_path)],
        input="y\n",
    )

    assert "Review" in listed.stdout
    assert deleted.exit_code == 0
    assert "Session deleted" in deleted.stdout
