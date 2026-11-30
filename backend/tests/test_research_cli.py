import json
from pathlib import Path
from typer.testing import CliRunner
from forge.config import ForgeSettings

from forge.cli import app
from forge.research.models import (
    ResearchQuery,
    ResearchReport,
    ResearchSource,
    ResearchStatus,
    RetrievedDocument,
)


def test_research_cli_help():
    runner = CliRunner()
    result = runner.invoke(app, ["research", "--help"])
    assert result.exit_code == 0
    assert "Web research, documentation retrieval" in result.stdout
    assert "fetch" in result.stdout
    assert "cache" in result.stdout


def test_research_cli_query_with_mock_service(tmp_path: Path, monkeypatch):
    runner = CliRunner()

    class FakeResearchService:
        def __init__(self, root):
            self.workspace_root = root

        async def research(self, query: ResearchQuery):
            src = ResearchSource(
                source_id="src_1",
                canonical_url="https://docs.pydantic.dev/latest/",
                original_url="https://docs.pydantic.dev/latest/",
                page_title="Pydantic Overview",
                domain="docs.pydantic.dev",
                retrieval_timestamp="2026-01-01T00:00:00Z",
                content_type="text/html",
                extracted_text="Pydantic is a data validation library.",
                content_hash="h1",
                retrieval_status="success",
                relevance_score=80.0,
            )
            return ResearchReport(
                research_id="rep_cli_test",
                query=query,
                sources=[src],
                verified_facts=["Pydantic is a data validation library."],
                status=ResearchStatus.COMPLETED,
            )

    monkeypatch.setattr("forge.cli.ResearchService", FakeResearchService)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["research", "Pydantic v2 validation", "--limit", "3"])
    assert result.exit_code == 0
    assert "Retrieved & Ranked Sources" in result.stdout
    assert "Pydantic" in result.stdout
    assert "Overview" in result.stdout
    assert "Type" in result.stdout
    assert "Version" in result.stdout and "relevance" in result.stdout
    assert "rep_cli_test" in result.stdout


def test_research_cli_fetch(tmp_path: Path, monkeypatch):
    runner = CliRunner()

    class FakeResearchService:
        def __init__(self, root):
            pass

        async def fetch_url(self, url: str):
            return RetrievedDocument(
                canonical_url=url,
                original_url=url,
                title="Mock Fetch Doc",
                domain="example.com",
                content_type="text/html",
                extracted_text="Fetched body content for testing.",
                content_hash="abc",
            )

    monkeypatch.setattr("forge.cli.ResearchService", FakeResearchService)
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["research", "fetch", "https://example.com/docs"])
    assert result.exit_code == 0
    assert "Mock Fetch Doc" in result.stdout
    assert "Fetched body content" in result.stdout


def test_research_cli_cache_commands(tmp_path: Path, monkeypatch):
    runner = CliRunner()

    class FakeCache:
        def status(self):
            return {
                "total_documents": 5,
                "total_size_mb": 1.25,
                "max_documents_limit": 500,
                "max_bytes_limit_mb": 50.0,
                "ttl_days": 7,
                "expired_documents": 0,
                "oldest_entry": "2026-01-01",
                "newest_entry": "2026-01-02",
            }

        def clear(self):
            return 5

    class FakeResearchService:
        def __init__(self, root):
            self.cache = FakeCache()

    monkeypatch.setattr("forge.cli.ResearchService", FakeResearchService)
    monkeypatch.chdir(tmp_path)

    # status
    res_status = runner.invoke(app, ["research", "cache", "--status"])
    assert res_status.exit_code == 0
    assert "Research Cache Status" in res_status.stdout
    assert "1.25 MB" in res_status.stdout

    # clear
    res_clear = runner.invoke(app, ["research", "cache", "--clear"])
    assert res_clear.exit_code == 0
    assert "Cleared 5 document(s)" in res_clear.stdout


def test_doctor_configuration_does_not_make_network_request(monkeypatch):
    monkeypatch.setattr("forge.cli.ForgeSettings", lambda: ForgeSettings(search_provider="auto", brave_search_api_key="private-key", tavily_api_key=None, searxng_url=None))
    monkeypatch.setattr("forge.cli.get_search_provider", lambda _: (_ for _ in ()).throw(AssertionError("unexpected live call")))
    result = CliRunner().invoke(app, ["research", "doctor"])
    assert result.exit_code == 0
    assert "configured" in result.stdout
    assert "private-key" not in result.stdout
    assert "Configuration only" in result.stdout


def test_doctor_live_failure_never_falls_back_or_displays_secret(monkeypatch):
    from forge.research.providers.base import SearchError
    calls = []
    class BrokenProvider:
        name = "brave"
        async def search(self, query):
            calls.append(query)
            raise SearchError("private-key", public_message="Authentication failed")
    monkeypatch.setattr("forge.cli.ForgeSettings", lambda: ForgeSettings(search_provider="brave", brave_search_api_key="private-key"))
    monkeypatch.setattr("forge.cli.get_search_provider", lambda _: BrokenProvider())
    result = CliRunner().invoke(app, ["research", "doctor", "--live"])
    assert result.exit_code == 1
    assert len(calls) == 1 and calls[0].limit == 1
    assert "private-key" not in result.stdout
    assert "Authentication failed" in result.stdout


def test_live_evaluation_defaults_to_observation_only_and_judge_is_explicit(tmp_path: Path, monkeypatch):
    """The default command must not even initialize a potentially paid judge."""
    class FakeResearchService:
        def __init__(self, root, refresh_cache=False):
            self.settings = ForgeSettings()
            self.search_provider = type("Provider", (), {"name": "mock"})()

        async def research(self, query):
            return ResearchReport(query=query, sources=[])

        async def fetch_url(self, url):
            return RetrievedDocument(canonical_url=url, original_url=url, title="Reference", domain="example.com", content_type="text/html", extracted_text="Reference text long enough for evaluation.")

    initialized = []
    class Judge:
        name = "fake"
        async def generate(self, request):
            initialized.append("called")
            return type("Response", (), {"content": "answer"})()

    monkeypatch.setattr("forge.cli.ResearchService", FakeResearchService)
    monkeypatch.setattr("forge.cli.get_provider", lambda *args: initialized.append("initialized") or Judge())
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    output = tmp_path / "live.json"
    default = runner.invoke(app, ["research", "evaluate-live", "--output", str(output)])
    assert default.exit_code == 0, default.output
    assert initialized == []
    assert json.loads(output.read_text(encoding="utf-8"))["evaluation_mode"] == "observation_only"
    judged = runner.invoke(app, ["research", "evaluate-live", "--judge", "--output", str(output)])
    assert judged.exit_code == 0, judged.output
    assert "initialized" in initialized
    no_judge = runner.invoke(app, ["research", "evaluate-live", "--judge", "--no-judge", "--output", str(output)])
    assert no_judge.exit_code == 0, no_judge.output
    assert json.loads(output.read_text(encoding="utf-8"))["evaluation_mode"] == "observation_only"
