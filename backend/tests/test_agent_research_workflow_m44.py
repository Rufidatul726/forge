import asyncio
from pathlib import Path

from forge.agent import AgentService, AgentTaskRequest
from forge.config import ForgeSettings
from forge.providers.models import ChatMessage, GenerationResult
from forge.research.models import ResearchQuery, ResearchReport, ResearchSource, ResearchStatus


def run(coro):
    return asyncio.run(coro)


class CapturingProvider:
    async def generate(self, request):
        self.request = request
        return GenerationResult(model=request.model, content="planned", done=True)


class FakeResearch:
    def __init__(self, report=None, error=False):
        self.report, self.error, self.calls = report, error, []

    def list_reports(self, limit=50):
        return []

    async def research(self, query):
        self.calls.append(query)
        if self.error:
            raise RuntimeError("offline")
        return self.report


def source(source_id="src_1", *, status="success", text="FastAPI 0.115 supports Annotated dependencies."):
    return ResearchSource(
        source_id=source_id, canonical_url="https://fastapi.tiangolo.com/dependencies/",
        original_url="https://fastapi.tiangolo.com/dependencies/", page_title="Dependencies",
        domain="fastapi.tiangolo.com", retrieval_timestamp="2026-01-01T00:00:00Z",
        content_type="text/html", extracted_text=text if status == "success" else "",
        content_hash="hash" if status == "success" else "", retrieval_status=status,
        evidence_basis="content_verified" if status == "success" else "metadata_only",
    )


def settings():
    return ForgeSettings(agent_research_context_max_tokens=300, agent_research_max_chars_per_source=256)


def test_repository_only_task_skips_research(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("forge.agent.service.get_settings", settings)
    research = FakeResearch()
    provider = CapturingProvider()
    result = run(AgentService(tmp_path, provider, research_service=research).run(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Rename the local helper in this repository.")])
    ))
    assert research.calls == []
    assert result.research_diagnostics["skipped_reason"]


def test_external_versioned_task_adds_only_verified_bounded_evidence(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("forge.agent.service.get_settings", settings)
    report = ResearchReport(
        query=ResearchQuery(query="x"), status=ResearchStatus.PARTIAL,
        sources=[source(), source("src_2", status="failed")],
    )
    research, provider = FakeResearch(report), CapturingProvider()
    result = run(AgentService(tmp_path, provider, research_service=research).run(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Use FastAPI 0.115 documentation to implement a dependency.")])
    ))
    assert research.calls[0].package.lower() == "fastapi"
    assert research.calls[0].version == "0.115"
    prompt = provider.request.messages[0].content
    assert "EXTERNAL RESEARCH (SEPARATE FROM REPOSITORY CONTEXT)" in prompt
    assert "FastAPI 0.115 supports" in prompt
    assert "src_2" in result.research_diagnostics["excluded_source_ids"]
    assert result.research_diagnostics["incomplete_reason"]


def test_research_failure_does_not_break_repository_workflow(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("forge.agent.service.get_settings", settings)
    research, provider = FakeResearch(error=True), CapturingProvider()
    result = run(AgentService(tmp_path, provider, research_service=research).run(
        AgentTaskRequest(model="test", messages=[ChatMessage(role="user", content="Check FastAPI 0.115 API docs.")])
    ))
    assert result.generation.content == "planned"
    assert result.research_diagnostics["incomplete_reason"] == "documentation research was unavailable"
