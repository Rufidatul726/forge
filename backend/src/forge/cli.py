import asyncio
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import typer
from git import InvalidGitRepositoryError, Repo
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from forge.config import ForgeSettings, forge_directory, instructions_path
from forge.context import (
    CheckpointManager,
    Workspace,
    WorkspaceError,
    WriteProposal,
)
from forge.execution import CommandError, CommandProposal, CommandRunner
from forge.execution.changes import describe as describe_changes
from forge.execution.git import GitUnavailableError, hardened_diff
from forge.execution.models import CommandResult, SandboxUnavailableError
from forge.execution.selection import (
    BACKEND_NAMES,
    ExecutionBackendConfig,
    ExecutionConfigError,
    create_backend,
    load_execution_backend_config,
)
from forge.agent import (
    AgentService,
    AgentTaskRequest,
    ExecutionPolicy,
    ImplementationPlan,
    load_execution_policy_config,
)
from forge.providers import ProviderError, ProviderRequestError, get_provider, provider_timeout_seconds
from forge.providers.models import ChatMessage
from forge.sessions import SessionNotFoundError, SessionStore
from forge.intelligence.context import TokenBudgetBuilder
from forge.intelligence.indexer import RepositoryIndexer
from forge.intelligence.parsers.registry import get_parser_for_language
from forge.intelligence.retrieval import ContextRetrievalEngine
from forge.intelligence.scanner import RepoScanner, detect_language, is_test_file
from forge.intelligence.store import IndexStore
from forge.research import (
    FetcherError,
    ResearchQuery,
    ResearchService,
    compare_baseline,
    evaluate_benchmark,
)
from forge.research.providers.base import SearchError
from forge.research.providers import get_search_provider
from forge.research.live_evaluation import LIVE_QUERIES, evaluate_live, load_live_cases

from typer.core import TyperGroup

class ResearchTyperGroup(TyperGroup):
    def parse_args(self, ctx, args):
        if args and args[0] not in self.commands and not args[0].startswith("-") and args[0] not in {"--help", "-h"}:
            args = ["query"] + args
        return super().parse_args(ctx, args)

app = typer.Typer(
    name="forge",
    help="A model-agnostic AI coding agent for the terminal.",
    no_args_is_help=False,
)
sessions_app = typer.Typer(help="Manage persistent workspace sessions.")
research_app = typer.Typer(cls=ResearchTyperGroup, help="Web research, documentation retrieval, and evidence grounding.")
app.add_typer(sessions_app, name="sessions")
app.add_typer(research_app, name="research")
console = Console()


def resolve_workspace(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise typer.BadParameter(f"Workspace does not exist: {resolved}")
    if not resolved.is_dir():
        raise typer.BadParameter(f"Workspace is not a directory: {resolved}")
    return resolved


async def _resolve_cli_model_name(provider_name: str, provider: Any, settings: ForgeSettings) -> str:
    """Resolve the concrete model ID without assuming an Ollama installation."""
    if provider_name == "ollama":
        if settings.ollama_model:
            return settings.ollama_model
        models = await provider.list_models()
        if not models:
            raise ValueError("Ollama reports no installed models. Install one or set OLLAMA_MODEL.")
        return models[0]
    return {
        "gemini": settings.gemini_model,
        "openrouter": settings.openrouter_model,
    }.get(provider_name, provider_name)


def _inspection_trace(result: Any) -> dict[str, Any]:
    return {
        "context_paths": [
            item.path
            for item in result.context_manifest.included_items
            if item.path not in {"PROJECT_INSTRUCTIONS", "REPOSITORY_MAP"}
        ] if result.context_manifest else [],
        "tool_calls": [
            {
                "name": outcome.name,
                "ok": outcome.ok,
                "reused": outcome.reused,
                "observed_paths": outcome.observed_paths,
            }
            for outcome in result.tool_outcomes
        ],
        "inspected_paths": result.research_diagnostics.get("inspected_paths", []),
        "context_only_paths": result.research_diagnostics.get("context_only_paths", []),
    }


def _write_acceptance_record(
    output: Path,
    *,
    prompt: str,
    provider: str,
    model: str,
    session_id: str,
    result: Any,
    planned_evidence: dict[str, Any] | None = None,
) -> Path:
    """Write a reviewable live-acceptance artifact without inferring human approval."""
    inspection = _inspection_trace(result)
    research = result.research_diagnostics
    observed_paths = inspection["inspected_paths"]
    record = {
        "schema_version": 1,
        "recorded_at": datetime.now(UTC).isoformat(),
        "task": {"prompt": prompt, "provider": provider, "model": model, "session_id": session_id},
        "report_ids": research.get("report_ids", []),
        "research_queries": research.get("queries", []),
        "inspection_trace": inspection,
        "cache_decisions": {
            "report": research.get("cache_decision"),
            "reused_report": research.get("reused_report", False),
            "recovery_attempted": research.get("recovery_attempted", False),
            "recovery_reason": research.get("recovery_reason"),
            "source_retrieval": [
                {
                    "report_id": report.get("report_id"),
                    "source_id": source.get("source_id"),
                    "origin": source.get("retrieval_origin", "unknown"),
                    "timestamp": source.get("retrieval_timestamp"),
                }
                for report in research.get("reports", [])
                for source in report.get("sources", [])
            ],
        },
        "citations": {
            "available": research.get("available_citations", {}),
            "used": research.get("used_citations", []),
            "rejected": research.get("rejected_citations", {}),
        },
        "final_answer": result.generation.content,
        "manual_verification": {
            "status": "pending_human_review",
            "claim_review": {
                "citation_ids": research.get("used_citations", []),
                "instruction": "Verify each material claim against its cited excerpt and source; provenance alone does not prove entailment.",
            },
            "path_review": {
                "observed_paths": observed_paths,
                "repository_inspection_incomplete": research.get("repository_inspection_incomplete", False),
                "unsupported_paths": research.get("unsupported_paths", []),
                "instruction": "Verify every repository path and proposed verification command in the final answer against this trace and the workspace.",
            },
            "version_compatibility_uncertain": research.get("version_compatibility_uncertain", False),
        },
    }
    if planned_evidence is not None:
        record["planned_run"] = planned_evidence
        # Planned runs use the deterministic report rather than model claims.
        record["final_answer"] = None
    resolved = output.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f"{resolved.name}.tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(resolved)
    return resolved


# Commands run through the host backend: application policy, not an OS
# sandbox (docs/M6_EXECUTION_ISOLATION_DESIGN.md). Say so wherever such a
# command is approved.
UNSANDBOXED_NOTICE = (
    "Not sandboxed: commands run with your user account's access to files, "
    "the network and credentials, and can run any code in this repository."
)
SANDBOX_WORKSPACE_NOTICE = (
    "The command can change files in this workspace, and those changes are not "
    "checkpointed. .git is read-only; .forge and credential files are hidden."
)
SANDBOX_OPTION_HELP = "Where approved commands run: docker (sandboxed) or host (not sandboxed)."
NO_FALLBACK_HINT = "Forge does not fall back to the host. To run it unsandboxed, re-run with --sandbox host."


def _backend_config(root: Path, sandbox: str | None) -> ExecutionBackendConfig:
    """Read the backend choice, refusing a configuration it cannot apply."""
    try:
        config = load_execution_backend_config(root, cli_backend=sandbox)
    except ExecutionConfigError as error:
        console.print(Text(f"Execution configuration error: {error}", style="red"))
        raise typer.Exit(code=1) from None
    for notice in config.notices:
        console.print(Text(f"Warning: {notice}", style="yellow"))
    return config


def _tool_outcome_record(outcome: Any) -> dict[str, object]:
    """The session record of one agent tool call.

    For a command it says where the command ran (or would have): the backend,
    its isolation, the image ID and the run ID, which the logs and a sandbox
    container's label carry too. Never the arguments or the output.
    """
    record: dict[str, object] = {"name": outcome.name, "ok": outcome.ok}
    if outcome.name == "run_command":
        record.update(
            status=outcome.command_status,
            backend=outcome.command_backend,
            isolation=outcome.command_isolation,
            image_id=outcome.command_image_id,
            run_id=outcome.command_run_id,
            changed_path_count=outcome.command_changed_path_count,
            outside_link_count=outcome.command_outside_link_count,
        )
    return record


def _describe_command_record(record: dict[str, object]) -> str:
    backend = record.get("backend")
    if backend is None:
        # Recorded before M6.3, or refused before any backend was chosen.
        where = "backend not recorded"
    elif record.get("isolation") is None:
        # Refused before the backend reported what it enforces.
        where = f"{backend} selected"
    elif record.get("isolation") == "none":
        where = f"{backend} (not sandboxed)"
    else:
        where = f"{backend} ({record.get('isolation')}, image {record.get('image_id')})"
    status = record.get("status") or ("ok" if record.get("ok") else "failed")
    run = f", run {record['run_id']}" if record.get("run_id") else ""
    changed = record.get("changed_path_count")
    changes = f", {changed} workspace file(s) changed" if isinstance(changed, int) else ""
    outside = record.get("outside_link_count")
    if isinstance(outside, int) and outside:
        changes += f", {outside} new link(s) outside the workspace"
    return f"{status}: {where}{run}{changes}"


def _check_sandbox_option(sandbox: str | None) -> None:
    if sandbox is not None and sandbox not in BACKEND_NAMES:
        raise typer.BadParameter(f"--sandbox must be one of: {', '.join(BACKEND_NAMES)}")


def _report_run_details(result: CommandResult) -> None:
    if result.oom_killed:
        console.print("[red]The command was killed: it reached the sandbox memory limit.[/]")
    for error in result.cleanup_errors:
        console.print(Text(f"Warning: sandbox cleanup failed: {error}", style="yellow"))
    if result.changes is not None:
        style = "bold red" if result.changes.outside_links else "cyan"
        console.print(Text(describe_changes(result.changes, max_chars=8000), style=style, overflow="fold"))


def _report_reclaim(backend: object) -> None:
    """Say what the sandbox's first-use sweep removed or could not remove."""
    report = getattr(backend, "last_reclaim", None)
    if report is None:
        return
    if report.removed:
        console.print(Text(
            f"Removed {len(report.removed)} sandbox container(s) left by an earlier Forge run.", style="yellow"
        ))
    for error in report.errors:
        console.print(Text(f"Warning: leftover sandbox containers could not be checked or removed: {error}",
                           style="yellow"))
    if report.unowned:
        console.print(Text(
            f"{report.unowned} sandbox container(s) without an owner label were left alone (made by an older "
            "Forge, or by another user). List them with "
            "docker ps -a --filter label=forge.exec=1 and remove yours with docker rm -f <name>.",
            style="dim", overflow="fold",
        ))


def confirm_command(proposal: CommandProposal) -> bool:
    """Show the exact command and ask for approval, defaulting to no."""
    console.print("[yellow]Command permission required[/]")
    console.print(Text(f"Executable: {proposal.executable_path}", overflow="fold"))
    console.print("Arguments:")
    for index, argument in enumerate(proposal.argv):
        console.print(Text(f"  [{index}] {argument!r}", overflow="fold"))
    console.print(Text(f"Working directory: {proposal.working_directory}", overflow="fold"))
    console.print(f"Timeout: {proposal.timeout_seconds:g}s")
    backend = proposal.backend
    if backend.sandboxed:
        # Only what the backend reported it enforces for this run.
        console.print(Text(f"Sandbox: {backend.name} container", style="bold green"))
        if backend.image:
            console.print(Text(f"  Image: {backend.image} ({backend.image_id})", overflow="fold"))
        console.print(f"  Network: {backend.network}")
        if backend.limits:
            console.print(f"  Limits: {backend.limits.describe()}")
        console.print(Text(f"  {SANDBOX_WORKSPACE_NOTICE}", overflow="fold"))
    else:
        console.print(Text(UNSANDBOXED_NOTICE, style="bold red"))
    return typer.confirm("Run this exact command?", default=False)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    prompt: str | None = typer.Option(None, "-p", "--prompt", help="Ask Forge one question."),
    model: str | None = typer.Option(None, "--model", help="Select a model provider."),
    plan: bool = typer.Option(False, "--plan", help="Start in planning mode."),
    continue_session: bool = typer.Option(False, "--continue", help="Resume the previous session."),
    agent: bool = typer.Option(False, "--agent", help="Allow a bounded tool loop with per-action approval."),
    planned: bool = typer.Option(False, "--planned", help="Prepare and approve a plan before agent execution."),
    policy: str | None = typer.Option(None, "--policy", help="Execution policy: plan, normal, or autonomous."),
    allow_tool: list[str] | None = typer.Option(None, "--allow-tool", help="Allow specific tool autonomously without interactive prompt."),
    sandbox: str | None = typer.Option(None, "--sandbox", help=SANDBOX_OPTION_HELP),
    research_details: bool = typer.Option(False, "--research-details", help="Show research queries, evidence eligibility, and citations after a task."),
    fresh_research: bool = typer.Option(False, "--fresh-research", help="Bypass eligible report reuse and document cache for this task's research."),
    acceptance_record: Path | None = typer.Option(None, "--acceptance-record", help="Write a JSON artifact for manual live-acceptance review."),
    rollback: str | None = typer.Option(None, "--rollback", help="Rollback changes made in a specific task/checkpoint ID."),
) -> None:
    if ctx.invoked_subcommand is not None:
        return

    workspace = Path(".")
    root = resolve_workspace(workspace)

    if rollback is not None:
        mgr = CheckpointManager(root)
        target_id = rollback.strip()
        if not target_id:
            cps = mgr.list_checkpoints()
            if not cps:
                console.print("[yellow]No checkpoints recorded to rollback.[/]")
                return
            target_id = cps[0].task_id
        res = mgr.rollback(target_id)
        if res.restored:
            console.print(f"[green]Successfully restored {len(res.restored)} file(s):[/] {', '.join(res.restored)}")
        if res.conflicts:
            console.print(f"[red]Conflicting external changes detected for {len(res.conflicts)} file(s) (not overwritten):[/] {', '.join(res.conflicts)}")
        if not res.restored and not res.conflicts:
            console.print(f"[yellow]No files needed restoration for checkpoint {target_id}.[/]")
        return

    settings = ForgeSettings()
    if model:
        settings.default_model = model

    exec_policy: ExecutionPolicy = ExecutionPolicy.NORMAL
    if policy is not None:
        try:
            exec_policy = ExecutionPolicy(policy.lower())
        except ValueError:
            console.print(f"[red]Invalid policy:[/] {policy}. Must be one of: plan, normal, autonomous")
            raise typer.BadParameter(
                f"Invalid policy '{policy}'. Must be one of: plan, normal, autonomous"
            ) from None
    elif plan:
        exec_policy = ExecutionPolicy.PLAN

    policy_config = load_execution_policy_config(
        workspace_root=root,
        cli_policy=exec_policy if (policy is not None or plan) else None,
        cli_allowed_tools=allow_tool,
    )
    for notice in policy_config.notices:
        console.print(Text(f"Warning: {notice}", style="yellow"))
    _check_sandbox_option(sandbox)
    if sandbox is not None and not agent:
        raise typer.BadParameter("--sandbox requires --agent: only the agent runs commands")
    command_runner = None
    command_notice = UNSANDBOXED_NOTICE
    if agent:
        backend_config = _backend_config(root, sandbox)
        backend = create_backend(backend_config)
        if backend_config.backend == "docker":
            # Refuse now rather than on every command the model proposes.
            try:
                capabilities = asyncio.run(backend.preflight(root))
            except SandboxUnavailableError as error:
                console.print(Text(str(error), style="red"))
                console.print(Text(NO_FALLBACK_HINT, style="yellow"))
                raise typer.Exit(code=1) from None
            _report_reclaim(backend)
            command_notice = (
                f"Commands run in the Docker sandbox: image {capabilities.image_id}, "
                f"network {capabilities.network}."
            )
            console.print(Text(command_notice, style="green"))
        command_runner = CommandRunner(root, backend=backend)
    unapproved_tools = policy_config.unapproved_mutating_tools
    if agent and unapproved_tools:
        console.print(
            Panel(
                Text(
                    "Autonomous policy is active. These tools will run WITHOUT asking for approval: "
                    + ", ".join(sorted(unapproved_tools))
                    + (f"\n{command_notice}" if "run_command" in unapproved_tools else "")
                ),
                title="Approval disabled",
                border_style="red",
            )
        )

    if planned and (not agent or policy_config.policy != ExecutionPolicy.NORMAL):
        raise typer.BadParameter("--planned requires --agent in normal policy mode")

    if prompt:
        console.print(
            Panel(
                f"[bold]Model:[/] {settings.default_model}\n"
                f"[bold]Workspace:[/] {root}\n\n"
                f"{prompt}",
                title="Forge",
                border_style="cyan",
            )
        )
        try:
            provider = get_provider(settings.default_model, settings)
            model_name = asyncio.run(_resolve_cli_model_name(settings.default_model, provider, settings))
            task_messages = [ChatMessage(role="user", content=prompt)]
            store = SessionStore(root)

            session = None
            if continue_session:
                sessions = store.list(limit=100)
                if sessions:
                    session = store.get(sessions[0].id)
                    task_messages = [
                        ChatMessage(role=turn.role, content=turn.content)
                        for turn in session.turns
                    ] + task_messages
                    if len(task_messages) > 32:
                        task_messages = task_messages[-32:]
                    session_id = sessions[0].id
                else:
                    session = None
                    session_id = None
            else:
                session_id = None

            if session_id is None:
                summary = store.create(prompt[:120])
                session_id = summary.id

            task = AgentTaskRequest(
                model=model_name,
                messages=task_messages,
                session_id=session_id,
                max_tokens=512,
                research_fresh=fresh_research,
            )
            agent_service = AgentService(root, provider, command_runner=command_runner, settings=settings)
            verification_candidates = []
            planning_seconds = None
            execution_seconds = None
            preparation = None
            if agent:
                approved_plan = None
                if planned:
                    planning_started = time.monotonic()
                    prepared = asyncio.run(
                        agent_service.prepare_implementation_plan(task, planning_max_tokens=8192)
                    )
                    planning_seconds = time.monotonic() - planning_started
                    preparation = prepared
                    verification_candidates = prepared.verification_candidates
                    if prepared.plan is None:
                        console.print("[red]Plan validation failed; no execution was started.[/]")
                        for error in prepared.errors:
                            console.print(Text(error))
                        raise typer.Exit(code=1)
                    if prepared.plan.needs_clarification:
                        # Not an approvable plan: nothing is offered for
                        # approval and no write or command is started.
                        console.print(Panel(Text(prepared.plan.clarification_message()), title="Clarification needed", border_style="cyan"))
                        console.print("No plan was approved; no files were changed and no commands were run.")
                        store.append_exchange(
                            session_id,
                            [
                                ChatMessage(role="user", content=prompt),
                                ChatMessage(role="assistant", content=prepared.plan.clarification_message()),
                            ],
                            "clarification_requested",
                            {"missing_information": prepared.plan.missing_information},
                        )
                        return
                    console.print_json(prepared.plan.model_dump_json(indent=2))
                    if prepared.verification_candidates:
                        console.print(Panel(Text(json.dumps([item.model_dump() for item in prepared.verification_candidates], indent=2)), title="Suggested checks (not run)"))
                    if prepared.normalizations:
                        console.print(Panel(Text("\n".join(prepared.normalizations)), title="Forge corrected the plan's metadata (not the model's own output)", border_style="yellow"))
                    if not typer.confirm("Use this plan for the agent task?", default=False):
                        console.print("Plan declined; no execution was started.")
                        return
                    approved_plan = prepared.plan
                def approve_write(proposal: WriteProposal) -> bool:
                    console.print(
                        Panel(
                            Text(proposal.diff or "No changes to apply."),
                            title=f"Proposed change: {proposal.path}",
                            border_style="yellow",
                        )
                    )
                    return typer.confirm("Apply this exact change?", default=False)

                def approve_revision(candidate: ImplementationPlan) -> bool:
                    console.print(Panel(Text(candidate.model_dump_json(indent=2)), title="Proposed plan revision", border_style="cyan"))
                    return typer.confirm("Approve this plan revision?", default=False)

                execution_started = time.monotonic()
                result = asyncio.run(
                    agent_service.run_autonomous(
                        task,
                        approve_write=approve_write,
                        approve_command=confirm_command,
                        policy=policy_config.policy,
                        policy_config=policy_config,
                        on_plan=lambda text: console.print(Panel(Text(text), title="Proposed plan", border_style="cyan")),
                        approved_plan=approved_plan,
                        approve_revision=approve_revision if planned else None,
                    )
                )
                execution_seconds = time.monotonic() - execution_started
            else:
                result = asyncio.run(agent_service.run(task))
            if result.plan_execution is not None:
                from forge.agent.reporting import planned_run_report
                recorded_report = planned_run_report(result, verification_candidates)
                session_report = dict(recorded_report)
                session_report["commands"] = [
                    {key: value for key, value in command.items() if key not in {"argv", "cwd"}}
                    for command in recorded_report["commands"]
                ]
                session_report["suggested_checks"] = [
                    {key: value for key, value in check.items() if key not in {"argv", "cwd"}}
                    for check in recorded_report["suggested_checks"]
                ]
                session_answer = json.dumps(session_report, ensure_ascii=False)[:63_000]
            else:
                recorded_report = None
                session_answer = result.generation.content
            # One transaction for the whole exchange: the turns are never
            # stored without the outcomes that describe them.
            exchange_outcomes: list[tuple[str, dict[str, object]]] = [
                ("agent_tool", _tool_outcome_record(outcome)) for outcome in result.tool_outcomes
            ]
            exchange_outcomes.append(("research", result.research_diagnostics))
            if result.recovery_limit_reached:
                exchange_outcomes.append(("recovery_limit", {"reached": True}))
            plan_states = (
                [step.model_dump(mode="json") for step in result.plan_execution.steps]
                if result.plan_execution is not None
                else None
            )
            if plan_states is not None:
                exchange_outcomes.append(("plan_execution", {"steps": plan_states}))
            store.append_exchange(
                session_id,
                [
                    ChatMessage(role="user", content=prompt),
                    ChatMessage(role="assistant", content=session_answer),
                ],
                "generation",
                {"model": result.generation.model, "done": result.generation.done},
                additional_outcomes=exchange_outcomes,
            )
            if result.plan_execution is not None:
                console.print(Panel(Text(json.dumps(plan_states, indent=2)), title="Planned write outcomes"))
                command_outcomes = [outcome for outcome in result.tool_outcomes if outcome.name == "run_command"]
                if command_outcomes:
                    console.print("Command results (these are not automatically classified as tests):")
                    for outcome in command_outcomes:
                        if outcome.command_timed_out is None:
                            status = "not executed"
                        elif outcome.command_timed_out:
                            status = "timed out"
                        else:
                            status = f"exit code {outcome.command_exit_code}"
                        if outcome.command_output_truncated:
                            status += "; output truncated"
                        if outcome.command_status:
                            status += f"; category: {outcome.command_status}"
                        if outcome.command_status == "nonzero_exit":
                            status += "; cause and relation to changes unknown (see report for possible hints)"
                        console.print(Text(f"{outcome.command_argv!r}: {status}\n{outcome.result}"))
                else:
                    console.print("No commands were run; verification remains unconfirmed.")
                console.print(Panel(Text(json.dumps(recorded_report, indent=2)), title="Recorded completion report"))
            else:
                console.print(result.generation.content, markup=False)
            if acceptance_record is not None:
                written = _write_acceptance_record(
                    acceptance_record,
                    prompt=prompt,
                    provider=settings.default_model,
                    model=model_name,
                    session_id=session_id,
                    result=result,
                    planned_evidence={
                        "plan": result.plan_execution.plan.model_dump(mode="json"),
                        "preparation": {
                            "validated": True,
                            "repaired": preparation.repaired,
                            "normalizations": preparation.normalizations,
                            "errors": preparation.errors,
                            "duration_seconds": planning_seconds,
                        },
                        "execution_duration_seconds": execution_seconds,
                        "report": recorded_report,
                    } if result.plan_execution is not None and preparation is not None else None,
                )
                console.print(f"[green]Acceptance record:[/] {written}")
            if research_details:
                inspection = _inspection_trace(result)
                console.print(Panel(Text(json.dumps(inspection, indent=2)), title="Inspection diagnostics", border_style="dim"))
            research = result.research_diagnostics
            if research:
                if research.get("performed"):
                    console.print(
                        f"[dim]Research: {len(research.get('queries', []))} query(s); "
                        f"evidence sources: {', '.join(research.get('retrieved_source_ids', [])) or 'none'}; "
                        f"excluded: {', '.join(research.get('excluded_source_ids', [])) or 'none'}[/]"
                    )
                    if research_details:
                        details = {key: value for key, value in research.items() if key != "query_keys"}
                        console.print(Panel(Text(json.dumps(details, indent=2)), title="Research diagnostics", border_style="dim"))
                    if research.get("incomplete_reason"):
                        console.print(Text(f"Research uncertainty: {research['incomplete_reason']}", style="yellow"))
                    if research.get("quota_denials"):
                        console.print(f"[dim]Research quota denied {research['quota_denials']} call(s).[/]")
                    if research.get("step_limit_reached"):
                        console.print("[dim]Agent tool-step limit reached; final response was requested without tools.[/]")
                else:
                    console.print(f"[dim]Research skipped: {research.get('skipped_reason', 'not needed')}[/]")
            console.print(f"[dim]Session: {session_id}[/]")
        except (ProviderError, WorkspaceError, CommandError, SessionNotFoundError, ValueError) as error:
            message = getattr(error, "public_message", str(error))
            console.print(f"[red]Could not run prompt:[/] {message}")
            if isinstance(error, ProviderRequestError) and error.status_code is not None:
                console.print(f"Provider HTTP status: {error.status_code}")
                if error.operator_hint:
                    console.print(f"[yellow]{error.operator_hint}[/]")
            raise typer.Exit(code=1) from error
        return

    if continue_session:
        console.print("[yellow]No saved session is available yet.[/] ")
        return

    console.print(
        Panel.fit(
            "[bold cyan]Forge[/]\n"
            "Repository-aware coding agent\n\n"
            "No provider is configured by default. "
            "Run [bold]forge models[/] to inspect available providers.",
            border_style="cyan",
        )
    )
    mode = policy.lower() if policy else ("plan" if plan else "normal")
    console.print(f"[dim]Workspace:[/] {root}")
    console.print(f"[dim]Mode:[/] {mode}")
    if plan:
        console.print("[yellow]Planning mode is enabled; no files will be modified.[/] ")


@app.command()
def init(workspace: Path = typer.Argument(Path("."), help="Workspace to initialize.")) -> None:
    root = resolve_workspace(workspace)
    forge_dir = forge_directory(root)
    instruction_file = instructions_path(root)
    forge_dir.mkdir(parents=True, exist_ok=True)

    created = False
    if not instruction_file.exists():
        instruction_file.write_text(
            "# Forge Project Instructions\n\n"
            "## Overview\n"
            "Describe this project, its architecture, and its development conventions.\n\n"
            "## Commands\n"
            "- Tests: \n"
            "- Lint: \n"
            "- Build: \n",
            encoding="utf-8",
        )
        created = True

    console.print(f"[green]Initialized Forge workspace[/] at {root}")
    if created:
        console.print(f"Created [bold]{instruction_file}[/]")
    console.print(f"Runtime directory: [bold]{forge_dir}[/]")


def _session_store(workspace: Path) -> SessionStore:
    return SessionStore(resolve_workspace(workspace))


@sessions_app.command("create")
def create_session(
    title: str = typer.Option("New session", "--title", help="Session title."),
    workspace: Path = typer.Option(Path("."), "--workspace", help="Workspace root."),
) -> None:
    try:
        session = _session_store(workspace).create(title)
    except ValueError as error:
        console.print(f"[red]Could not create session:[/] {error}")
        raise typer.Exit(code=1) from error
    console.print(f"[green]Created session[/] {session.id}")


@sessions_app.command("list")
def list_sessions(
    workspace: Path = typer.Option(Path("."), "--workspace", help="Workspace root."),
) -> None:
    sessions = _session_store(workspace).list()
    if not sessions:
        console.print("[dim]No saved sessions.[/]")
        return
    table = Table(title="Forge Sessions")
    table.add_column("ID")
    table.add_column("Title")
    table.add_column("Turns")
    table.add_column("Updated")
    for session in sessions:
        table.add_row(session.id, session.title, str(session.turn_count), session.updated_at)
    console.print(table)



@sessions_app.command("show")
def show_session(
    session_id: str = typer.Argument(help="Session ID."),
    workspace: Path = typer.Option(Path("."), "--workspace", help="Workspace root."),
) -> None:
    try:
        session = _session_store(workspace).get(session_id)
    except SessionNotFoundError as error:
        console.print("[red]Session was not found.[/]")
        raise typer.Exit(code=1) from error
    console.print(f"[bold]{session.summary.title}[/] ({session.summary.id})")
    for turn in session.turns:
        console.print(Text(f"{turn.role}: {turn.content}"))
    if not session.turns:
        console.print("[dim]No conversation turns.[/]")
    commands = [
        outcome.payload for outcome in session.outcomes
        if outcome.kind == "agent_tool" and outcome.payload.get("name") == "run_command"
    ]
    if commands:
        console.print("[bold]Commands:[/]")
        for record in commands:
            console.print(Text(f"  {_describe_command_record(record)}", overflow="fold"))


@sessions_app.command("delete")
def delete_session(
    session_id: str = typer.Argument(help="Session ID."),
    workspace: Path = typer.Option(Path("."), "--workspace", help="Workspace root."),
) -> None:
    if not typer.confirm(f"Delete session {session_id}?", default=False):
        console.print("[dim]Session was not deleted.[/]")
        raise typer.Exit(code=1)
    try:
        _session_store(workspace).delete(session_id)
    except SessionNotFoundError as error:
        console.print("[red]Session was not found.[/]")
        raise typer.Exit(code=1) from error
    console.print("[green]Session deleted.[/]")


@app.command()
def models() -> None:
    settings = ForgeSettings()
    table = Table(title="Model Providers")
    table.add_column("Provider")
    table.add_column("Execution")
    table.add_column("Status")

    ollama_models: list[str] = []
    try:
        ollama_models = asyncio.run(get_provider("ollama", settings).list_models())
        ollama_status = "Available" if ollama_models else "No models installed"
    except ProviderError as error:
        ollama_status = "Unavailable"
        console.print(f"[yellow]{error.public_message}[/]")

    table.add_row("Ollama", "Local", ollama_status)
    for provider_name, label, configured in (
        ("gemini", "Gemini", settings.gemini_api_key is not None),
        ("openrouter", "OpenRouter", settings.openrouter_api_key is not None),
    ):
        status = "Not configured"
        if configured:
            try:
                available_models = asyncio.run(
                    get_provider(provider_name, settings).list_models()
                )
                status = "Available" if available_models else "No models available"
            except ProviderError as error:
                status = "Unavailable"
                console.print(f"[yellow]{label}: {error.public_message}[/]")
        table.add_row(label, "Cloud API", status)
    console.print(table)
    if ollama_models:
        console.print(f"Ollama models: {', '.join(ollama_models)}")


@app.command("files")
def list_files(
    workspace: Path = typer.Argument(Path("."), help="Workspace to inspect."),
    pattern: str = typer.Option("**/*", "--pattern", help="Relative glob pattern."),
    limit: int = typer.Option(200, min=1, max=1000, help="Maximum files to list."),
) -> None:
    root = resolve_workspace(workspace)
    try:
        result = Workspace(root).list_files(pattern, limit=limit)
    except (WorkspaceError, ValueError) as error:
        console.print(f"[red]Could not list workspace files:[/] {error}")
        raise typer.Exit(code=1) from error

    for path in result.paths:
        console.print(path, markup=False)
    if result.truncated:
        console.print("[yellow]File list truncated; narrow the pattern or increase the limit.[/]")
    elif not result.paths:
        console.print("[dim]No readable files matched.[/]")


@app.command("read")
def read_file(
    path: str = typer.Argument(help="Workspace-relative file path."),
    workspace: Path = typer.Option(Path("."), "--workspace", help="Workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    try:
        content = Workspace(root).read_text(path)
    except WorkspaceError as error:
        console.print(f"[red]Could not read workspace file:[/] {error}")
        raise typer.Exit(code=1) from error
    console.print(content, markup=False, end="")


@app.command("write")
def write_file(
    path: str = typer.Argument(help="Workspace-relative file path."),
    content: str = typer.Option(..., "--content", help="Complete replacement file content."),
    workspace: Path = typer.Option(Path("."), "--workspace", help="Workspace root."),
    session_id: str | None = typer.Option(
        None,
        "--session",
        help="Existing session ID to receive approved change history.",
    ),
) -> None:
    root = resolve_workspace(workspace)
    selected_workspace = Workspace(root)
    session_store = None
    if session_id is not None:
        if len(session_id) != 32 or any(character not in "0123456789abcdef" for character in session_id):
            console.print("[red]Workspace write was not applied:[/] Invalid session ID.")
            raise typer.Exit(code=1)
        session_store = SessionStore(root)
        try:
            session_store.get(session_id)
        except SessionNotFoundError:
            console.print("[red]Workspace write was not applied:[/] Session was not found.")
            raise typer.Exit(code=1) from None

    def request_approval(proposal: WriteProposal) -> bool:
        console.print(
            Panel(
                Text(proposal.diff or "No changes to apply."),
                title=f"Proposed change: {proposal.path}",
                border_style="yellow",
            )
        )
        return typer.confirm("Apply this exact change?", default=False)

    try:
        result = selected_workspace.write_text(path, content, approve=request_approval)
    except WorkspaceError as error:
        console.print(f"[red]Workspace write was not applied:[/] {error}")
        raise typer.Exit(code=1) from error

    if result.changed:
        if session_store is not None:
            session_store.append_outcome(
                session_id,
                "workspace_write",
                {
                    "path": result.path,
                    "bytes_written": result.bytes_written,
                    "previous_sha256": result.previous_sha256,
                    "current_sha256": result.current_sha256,
                },
            )
        console.print(f"[green]Updated {result.path}[/] ({result.bytes_written} bytes)")
    else:
        console.print(f"[dim]No changes needed for {result.path}.[/]")


@app.command("search")
def search_files(
    query: str = typer.Argument(help="Text to search for."),
    workspace: Path = typer.Option(Path("."), "--workspace", help="Workspace root."),
    pattern: str = typer.Option("**/*", "--pattern", help="Relative glob pattern."),
    limit: int = typer.Option(100, min=1, max=1000, help="Maximum matching lines."),
    case_sensitive: bool = typer.Option(False, "--case-sensitive", help="Match case exactly."),
) -> None:
    root = resolve_workspace(workspace)
    try:
        result = Workspace(root).search_text(
            query,
            pattern=pattern,
            limit=limit,
            case_sensitive=case_sensitive,
        )
    except (WorkspaceError, ValueError) as error:
        console.print(f"[red]Could not search workspace:[/] {error}")
        raise typer.Exit(code=1) from error

    for match in result.matches:
        line = f"{match.line}…" if match.line_truncated else match.line
        console.print(f"{match.path}:{match.line_number}: {line}", markup=False)
    if result.files_skipped:
        console.print(f"[yellow]Skipped {result.files_skipped} unreadable or oversized file(s).[/]")
    if result.truncated:
        console.print("[yellow]Search results truncated; narrow the pattern or increase the limit.[/]")
    elif not result.matches:
        console.print("[dim]No matches found.[/]")


@app.command("run")
def run_command(
    command: list[str] = typer.Argument(
        ..., help="Approved development command and arguments."
    ),
    workspace: Path = typer.Option(Path("."), "--workspace", help="Workspace root."),
    cwd: str = typer.Option(".", "--cwd", help="Workspace-relative working directory."),
    timeout: float = typer.Option(
        30.0, min=0.1, max=300.0, help="Command timeout in seconds."
    ),
    sandbox: str | None = typer.Option(None, "--sandbox", help=SANDBOX_OPTION_HELP),
) -> None:
    _check_sandbox_option(sandbox)
    root = resolve_workspace(workspace)
    runner = CommandRunner(root, backend=create_backend(_backend_config(root, sandbox)))

    try:
        result = asyncio.run(
            runner.run(
                command,
                approve=confirm_command,
                cwd=cwd,
                timeout_seconds=timeout,
            )
        )
    except CommandError as error:
        _report_reclaim(runner.backend)
        console.print(f"[red]Command was not run:[/] {error}")
        if isinstance(error, SandboxUnavailableError):
            console.print(Text(NO_FALLBACK_HINT, style="yellow"))
        raise typer.Exit(code=1) from error

    _report_reclaim(runner.backend)
    if result.stdout:
        console.print(Text(result.stdout), end="")
    if result.stderr:
        console.print(Text(result.stderr, style="red"), end="")
    if result.stdout_truncated or result.stderr_truncated:
        console.print(
            "[yellow]Command output was truncated at the configured limit.[/]"
        )
    _report_run_details(result)
    if result.timed_out:
        console.print("[red]Command exceeded its timeout and was terminated.[/]")
        raise typer.Exit(code=124)
    raise typer.Exit(code=result.exit_code if result.exit_code is not None else 1)


@app.command()
def diff(workspace: Path = typer.Argument(Path("."), help="Repository to inspect.")) -> None:
    root = resolve_workspace(workspace)
    try:
        repo = Repo(root, search_parent_directories=True)
    except InvalidGitRepositoryError:
        console.print(f"[red]Not a Git repository:[/] {root}")
        raise typer.Exit(code=1) from None

    # Run git so the repository's configuration cannot choose a program
    # (fsmonitor, filters, external diff, textconv) for this read command.
    try:
        output = hardened_diff(Path(repo.working_tree_dir or root)).rstrip("\n")
    except GitUnavailableError as error:
        console.print(f"[red]Could not read the diff:[/] {error}")
        raise typer.Exit(code=1) from None
    if output:
        console.print(output)
    else:
        console.print("[dim]No unstaged changes.[/] ")


@app.command("index")
def index_command(
    status: bool = typer.Option(False, "--status", help="Show index status and statistics."),
    force: bool = typer.Option(False, "--force", help="Force a clean re-indexing run from scratch."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    store = IndexStore(root)

    if status:
        stats = store.get_stats()
        if not stats.last_run_at:
            console.print("[dim]No repository index found. Run 'forge index' to index the workspace.[/]")
            return

        table = Table(title="Repository Intelligence Index Status")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="bold green")

        table.add_row("Total Files Indexed", str(stats.total_files))
        table.add_row("Total Symbols Indexed", str(stats.total_symbols))
        table.add_row("Last Run Status", str(stats.last_run_status))
        table.add_row("Last Run Completed", str(stats.last_run_at))
        table.add_row("Last Run Duration", f"{stats.last_run_duration_ms:0.1f} ms")

        if stats.languages:
            langs_str = ", ".join(f"{k}: {v}" for k, v in stats.languages.items())
            table.add_row("Languages", langs_str)

        if stats.symbols_by_kind:
            kinds_str = ", ".join(f"{k}: {v}" for k, v in stats.symbols_by_kind.items())
            table.add_row("Symbols Breakdown", kinds_str)

        console.print(table)
        return

    indexer = RepositoryIndexer(root, store=store)
    try:
        console.print(f"[cyan]Indexing workspace:[/] {root} {'(forced full rebuild)' if force else '(incremental)'}...")
        stats = indexer.index(force=force)
        console.print(
            f"[green]Indexed repository successfully[/] in {stats.last_run_duration_ms:0.1f}ms: "
            f"[bold]{stats.total_files}[/] files, [bold]{stats.total_symbols}[/] symbols."
        )
    except Exception as error:
        console.print(f"[red]Indexing failed:[/] {error}")
        raise typer.Exit(code=1) from error


@app.command("map")
def map_command(
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    scanner = RepoScanner(root)
    inventory = scanner.scan()
    repo_map = scanner.generate_repo_map(inventory)

    console.print(Panel(repo_map.summary_text, title="Repository Intelligence Map", border_style="cyan"))
    console.print(repo_map.tree_text)


@app.command("symbols")
def symbols_command(
    query: str = typer.Argument(..., help="Symbol query to search for."),
    pattern: str = typer.Option("**/*", "--pattern", help="Glob pattern to filter code files."),
    limit: int = typer.Option(50, "--limit", help="Maximum number of matches."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    store = IndexStore(root)
    stats = store.get_stats()

    # If SQLite index has symbols, use persistent index
    if stats.total_symbols > 0:
        results = store.search_symbols(query, limit=limit)
        if not results:
            console.print("[dim]No matching symbols found in persistent index.[/]")
            return
        table = Table(title=f"Indexed Symbols matching '{query}'")
        table.add_column("Kind", style="cyan")
        table.add_column("Name", style="bold green")
        table.add_column("Location", style="yellow")
        table.add_column("Signature / Details", style="dim")
        for m in results:
            details = m.signature or (m.docstring[:60] if m.docstring else "")
            table.add_row(m.kind, m.name, f"{m.path}:{m.line_number}", details)
        console.print(table)
        return

    # Fallback to workspace regex symbol search
    ws = Workspace(root)
    try:
        ws_results = ws.search_symbols(query, pattern=pattern, limit=limit)
        if not ws_results.matches:
            console.print("[dim]No matching symbols found.[/]")
            return
        table = Table(title=f"Symbols matching '{query}'")
        table.add_column("Kind", style="cyan")
        table.add_column("Name", style="bold green")
        table.add_column("Location", style="yellow")
        table.add_column("Line", style="dim")
        for wm in ws_results.matches:
            table.add_row(wm.kind, wm.name, f"{wm.path}:{wm.line_number}", wm.line)
        console.print(table)
    except WorkspaceError as error:
        console.print(f"[red]Symbol search error:[/] {getattr(error, 'public_message', str(error))}")
        raise typer.Exit(code=1) from error


@app.command("references")
def references_command(
    symbol: str = typer.Argument(..., help="Symbol name to find references for."),
    limit: int = typer.Option(100, "--limit", help="Maximum number of references."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    store = IndexStore(root)
    stats = store.get_stats()

    if stats.total_symbols == 0:
        console.print("[yellow]Repository is not yet indexed. Indexing now...[/]")
        indexer = RepositoryIndexer(root, store=store)
        indexer.index()

    refs = store.find_references(symbol, limit=limit)
    if not refs:
        console.print(f"[dim]No references found for symbol '{symbol}'.[/]")
        return

    table = Table(title=f"References to '{symbol}'")
    table.add_column("Symbol", style="bold green")
    table.add_column("Location", style="yellow")
    table.add_column("Kind", style="cyan")
    table.add_column("Status", style="magenta")
    table.add_column("Target", style="dim")

    for r in refs:
        status = "[green]Resolved[/]" if r.get("is_resolved") else "[yellow]Unresolved[/]"
        target = r.get("target_path") or (r.get("target_symbol_name") or "-")
        table.add_row(
            r["symbol_name"],
            f"{r['source_path']}:{r['line_number']}",
            r["kind"],
            status,
            str(target),
        )
    console.print(table)


@app.command("explain")
def explain_command(
    path: str = typer.Argument(..., help="Workspace-relative file path to explain."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    ws = Workspace(root)

    try:
        content = ws.read_text(path)
    except WorkspaceError as error:
        console.print(f"[red]Could not read file:[/] {error}")
        raise typer.Exit(code=1) from error

    lang = detect_language(path)
    parser = get_parser_for_language(lang)

    extracted = parser.parse(path, content) if parser else None
    line_count = len(content.splitlines())
    byte_count = len(content.encode("utf-8"))

    console.print(
        Panel(
            f"[bold]Path:[/] {path}\n"
            f"[bold]Language:[/] {lang} ({line_count} lines, {byte_count:,} bytes)\n"
            f"[bold]Is Test File:[/] {'Yes' if is_test_file(path) else 'No'}",
            title=f"Explain File: {path}",
            border_style="cyan",
        )
    )

    if extracted and extracted.symbols:
        table = Table(title="Defined Symbols")
        table.add_column("Kind", style="cyan")
        table.add_column("Name", style="bold green")
        table.add_column("Line", style="yellow")
        table.add_column("Parent", style="dim")
        table.add_column("Signature / Doc", style="dim")
        for s in extracted.symbols:
            sig = s.signature or (s.docstring[:60] if s.docstring else "")
            table.add_row(s.kind.value if hasattr(s.kind, "value") else str(s.kind), s.name, str(s.line_number), s.parent_name or "-", sig)
        console.print(table)

    if extracted and extracted.imports:
        table_imp = Table(title="Imports")
        table_imp.add_column("Module", style="green")
        table_imp.add_column("Imported Names", style="cyan")
        table_imp.add_column("Line", style="dim")
        for imp in extracted.imports:
            table_imp.add_row(imp.module, ", ".join(imp.imported_names), str(imp.line_number))
        console.print(table_imp)

    # Check incoming references from index
    store = IndexStore(root)
    with store._session() as conn:
        incoming_rows = conn.execute(
            """
            SELECT references_index.symbol_name, references_index.line_number, files.relative_path AS caller
            FROM references_index
            JOIN files ON files.id = references_index.file_id
            WHERE references_index.target_path = ? AND files.is_deleted = 0
            LIMIT 20
            """,
            (path,),
        ).fetchall()
        if incoming_rows:
            table_inc = Table(title="Incoming References")
            table_inc.add_column("Caller File", style="yellow")
            table_inc.add_column("Line", style="dim")
            table_inc.add_column("Symbol Called", style="green")
            for inc in incoming_rows:
                table_inc.add_row(inc["caller"], str(inc["line_number"]), inc["symbol_name"])
            console.print(table_inc)


@app.command("context")
def context_command(
    task: str = typer.Argument(..., help="Task description to retrieve context for."),
    budget: int = typer.Option(4000, "--budget", help="Maximum token budget."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    retrieval = ContextRetrievalEngine(root)
    retrieved = retrieval.retrieve(task)

    builder = TokenBudgetBuilder(max_tokens=budget)
    built = builder.build_context(retrieved)

    # Manifest Table
    table = Table(title="Context Retrieval Manifest")
    table.add_column("Item / Path", style="bold green")
    table.add_column("Est. Tokens", style="cyan")
    table.add_column("Score", style="yellow")
    table.add_column("Relevance Reasons", style="dim")

    for item in built.manifest.included_items:
        table.add_row(item.path, str(item.tokens), f"{item.score:g}" if item.score else "-", "; ".join(item.reasons))
    console.print(table)

    if built.manifest.excluded_items:
        table_exc = Table(title="Excluded Candidates")
        table_exc.add_column("Path", style="dim")
        table_exc.add_column("Est. Tokens", style="dim")
        table_exc.add_column("Reason", style="red")
        for exc in built.manifest.excluded_items:
            table_exc.add_row(exc.path, str(exc.tokens), "; ".join(exc.reasons))
        console.print(table_exc)

    console.print(
        Panel(
            f"[bold]Task:[/] {task}\n"
            f"[bold]Total Estimated Tokens:[/] {built.manifest.used_tokens} / {built.manifest.budget_tokens}\n"
            f"[bold]Included Items:[/] {len(built.manifest.included_items)} | [bold]Excluded:[/] {len(built.manifest.excluded_items)}",
            title="Context Budget Summary",
            border_style="green",
        )
    )


@app.command("evaluate-planning")
def evaluate_planning_command(
    live: bool = typer.Option(False, "--live", help="Request plans from the configured provider for benchmark fixtures. Plans are validated and scored, never executed."),
    model: str | None = typer.Option(None, "--model", help="Provider name: ollama or gemini."),
    arm: list[str] = typer.Option([], "--arm", help="structured (schema sent as today) or unconstrained (schema withheld; Gemini only). Repeat for both; default structured."),
    rounds: int = typer.Option(1, "--rounds", min=1, max=100, help="Repetitions of every task in every arm."),
    seed: int = typer.Option(0, "--seed", help="Seed for the per-round task order."),
    task: list[str] = typer.Option([], "--task", help="Plan only this task ID (repeatable)."),
    dataset: str = typer.Option("m5-coding-3", "--dataset", help="Labelled dataset version."),
    configuration_id: str = typer.Option("default", "--configuration-id", help="Stable label for this provider configuration."),
    run_id: str | None = typer.Option(None, "--run-id", help="ID of a new run (checkpoint in .forge/evaluations/planning)."),
    resume: str | None = typer.Option(None, "--resume", help="Resume the named run with its stored configuration."),
    max_requests: int | None = typer.Option(None, "--max-requests", min=1, help="Provider requests allowed in this invocation; a sample starts only if its worst case fits."),
    max_provider_attempts: int = typer.Option(3, "--max-provider-attempts", min=1, max=5, help="Forge's attempts per provider request, including retries."),
    max_tokens: int | None = typer.Option(None, "--max-tokens", min=2048, max=8192, help="Output-token limit of every planning request, including any reasoning tokens (default 2048, the planner's floor). Stored with the run."),
    provider_timeout: float | None = typer.Option(None, "--provider-timeout", min=1.0, max=300.0, help="Bound each provider request."),
    provider_total_budget: float | None = typer.Option(None, "--provider-total-budget", min=1.0, max=3600.0, help="Bound the provider time of one sample, including retries."),
    output: Path | None = typer.Option(None, "--output", help="Write the machine-readable JSON report."),
    human_output: Path | None = typer.Option(None, "--human-output", help="Write the human-readable Markdown report."),
) -> None:
    """Evaluate offline plan-validation fixtures, or (--live) planning-only provider runs."""
    from forge.agent.evaluation import evaluate_plan_boundary_benchmark

    if not live:
        if any(value not in (None, [], False) for value in (model, arm, task, run_id, resume, max_requests, max_tokens, output, human_output)):
            raise typer.BadParameter("These options require --live", param_hint="--live")
        console.print_json(json.dumps(evaluate_plan_boundary_benchmark()))
        return
    from forge.agent.planning_evaluation import (PlanningEvaluationError, PlanningHarnessError, default_checkpoint_path,
        render_planning_report, run_planning_evaluation)

    if (run_id is None) == (resume is None):
        raise typer.BadParameter("Give --run-id for a new run or --resume for an existing one", param_hint="--run-id/--resume")
    name = run_id or resume or ""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", name):
        raise typer.BadParameter("Run ID must contain only letters, digits, underscores or hyphens", param_hint="--run-id/--resume")
    settings = ForgeSettings()
    if model:
        settings.default_model = model
    if settings.default_model not in ("ollama", "gemini"):
        raise typer.BadParameter("Planning evaluation supports ollama and gemini", param_hint="--model")
    if provider_timeout is not None:
        settings = settings.model_copy(update={"ollama_timeout_seconds": provider_timeout})
    try:
        provider = get_provider(settings.default_model, settings, timeout_seconds=provider_timeout)
        model_name = asyncio.run(_resolve_cli_model_name(settings.default_model, provider, settings))
        report = asyncio.run(run_planning_evaluation(
            provider, provider_name=settings.default_model, model=model_name,
            checkpoint_path=default_checkpoint_path(name), resume=resume is not None,
            configuration_id=configuration_id, arms=list(arm) or ["structured"], rounds=rounds, seed=seed,
            task_ids=list(task) or None, dataset_version=dataset, max_provider_attempts=max_provider_attempts,
            provider_timeout_seconds=provider_timeout_seconds(settings.default_model, settings, provider_timeout),
            provider_total_budget_seconds=provider_total_budget, max_requests=max_requests, max_tokens=max_tokens,
        ))
    except (ProviderError, PlanningEvaluationError, PlanningHarnessError, ValueError) as error:
        console.print(f"[red]Could not run planning evaluation:[/] {getattr(error, 'public_message', str(error))}")
        raise typer.Exit(code=1) from error
    text = render_planning_report(report)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if human_output is not None:
        human_output.parent.mkdir(parents=True, exist_ok=True)
        human_output.write_text(text + "\n", encoding="utf-8")
    console.print(text, markup=False, highlight=False)
    if report["run_status"] != "completed":
        console.print(f"[yellow]Run incomplete: {report['progress']['pending']} samples pending. Continue with --resume {name}.[/]")
        raise typer.Exit(code=2)


@app.command("compare-planning-reports")
def compare_planning_reports_command(
    first: Path = typer.Argument(..., help="JSON report from evaluate-planning --live."),
    second: Path = typer.Argument(..., help="JSON report to compare with the first."),
    arm: str = typer.Option("structured", "--arm", help="Arm to compare in both reports."),
) -> None:
    """Compare one arm across two planning runs (for example an Ollama control on two commits)."""
    from forge.agent.planning_evaluation import PlanningEvaluationError, compare_planning_reports

    try:
        comparison = compare_planning_reports(
            json.loads(first.read_text(encoding="utf-8")), json.loads(second.read_text(encoding="utf-8")), arm=arm,
        )
    except (OSError, KeyError, PlanningEvaluationError, json.JSONDecodeError) as error:
        console.print(f"[red]Could not compare planning reports:[/] {error}")
        raise typer.Exit(code=1) from error
    console.print_json(json.dumps(comparison))
    if not comparison["compatible"]:
        raise typer.Exit(code=2)


@app.command("evaluate-coding")
def evaluate_coding_command(
    output: Path | None = typer.Option(None, "--output", help="Write the machine-readable JSON report."),
    human_output: Path | None = typer.Option(None, "--human-output", help="Write the concise human-readable report."),
    live: bool = typer.Option(False, "--live", help="Run the configured provider through planned-agent M5 tasks."),
    model: str | None = typer.Option(None, "--model", help="Provider name: ollama, gemini, or openrouter."),
    configuration_id: str = typer.Option("default", "--configuration-id", help="Stable label for this provider configuration."),
    task: list[str] = typer.Option([], "--task", help="Run only this benchmark task ID (repeatable)."),
    verify_container: bool = typer.Option(False, "--verify-container", help="Independently verify each final snapshot in Docker."),
    container_image: str = typer.Option("forge-backend:latest", "--container-image", help="Local image used for snapshot verification."),
    provider_timeout: float | None = typer.Option(None, "--provider-timeout", min=1.0, max=300.0, help="Bound each provider request (Ollama, Gemini or OpenRouter); the applied budget is recorded in the report."),
    provider_total_budget: float | None = typer.Option(None, "--provider-total-budget", min=1.0, max=3600.0, help="Bound the total provider time spent on one coding task, including bounded retries."),
    run_id: str | None = typer.Option(None, "--run-id", help="Stable ID for a new durable live evaluation run."),
    resume: str | None = typer.Option(None, "--resume", help="Resume the named live evaluation run from .forge/evaluations."),
    dataset: str | None = typer.Option(None, "--dataset", help="Benchmark dataset version (default m5-coding-2). m5-coding-3 is scored by hidden behavioural checks and requires --verify-container for live runs."),
    sandbox: str | None = typer.Option(
        None, "--sandbox",
        help="Where the agent's commands run in a live run: docker (sandboxed) or host (not sandboxed). "
        "Default: docker with --verify-container, otherwise the configured backend.",
    ),
) -> None:
    """Run reference fixtures or an opt-in live planned-agent M5 evaluation."""
    from forge.agent.coding_benchmark import (render_coding_report, run_live_coding_benchmark,
        run_reference_coding_benchmark, write_coding_report)

    if resume is not None and not live:
        raise typer.BadParameter("--resume requires --live", param_hint="--resume")
    _check_sandbox_option(sandbox)
    if sandbox is not None and not live:
        raise typer.BadParameter(
            "--sandbox requires --live: the reference suite runs only the dataset's own solutions",
            param_hint="--sandbox",
        )
    if run_id is not None and resume is not None:
        raise typer.BadParameter("Choose --run-id for a new run or --resume, not both", param_hint="--run-id")
    if (run_id or resume) and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", run_id or resume or ""):
        raise typer.BadParameter("Run ID must contain only letters, digits, underscores or hyphens", param_hint="--run-id/--resume")
    if live:
        # The agent's commands run model-written code. With --verify-container
        # Docker is already required, so they run in the sandbox unless the
        # user explicitly chooses the host.
        backend_config = _backend_config(Path.cwd(), sandbox or ("docker" if verify_container else None))
        command_backend = create_backend(backend_config)
        if backend_config.backend == "docker":
            console.print(Text("The agent's commands run in the Docker sandbox (network: none).", style="green"))
        else:
            console.print(Text("The agent's commands run on the host. " + UNSANDBOXED_NOTICE, style="bold red"))
        settings = ForgeSettings()
        if model:
            settings.default_model = model
        if provider_timeout is not None:
            # ForgeSettings validates the bound when loaded from environment;
            # Typer validates this explicit evaluation override.
            settings = settings.model_copy(update={"ollama_timeout_seconds": provider_timeout})
        try:
            provider = get_provider(settings.default_model, settings, timeout_seconds=provider_timeout)
            model_name = asyncio.run(_resolve_cli_model_name(settings.default_model, provider, settings))
            report = asyncio.run(run_live_coding_benchmark(
                provider, provider_name=settings.default_model, model=model_name,
                configuration_id=configuration_id, task_ids=set(task) or None,
                verify_container=verify_container, container_image=container_image,
                # Record the timeout actually applied, for every provider.
                provider_timeout_seconds=provider_timeout_seconds(settings.default_model, settings, provider_timeout),
                provider_total_budget_seconds=provider_total_budget,
                checkpoint_path=(Path(".forge") / "evaluations" / f"{resume or run_id}.json") if (resume or run_id) else None,
                resume=resume is not None,
                dataset_version=dataset,
                command_backend=command_backend,
            ))
        except SandboxUnavailableError as error:
            console.print(Text(f"Could not run live coding evaluation: {error}", style="red"))
            console.print(Text(NO_FALLBACK_HINT, style="yellow"))
            raise typer.Exit(code=1) from error
        except (ProviderError, ValueError, RuntimeError) as error:
            console.print(f"[red]Could not run live coding evaluation:[/] {getattr(error, 'public_message', str(error))}")
            if "command_backend" in str(error) or "command_image_id" in str(error):
                console.print(Text(
                    "This run's commands ran on another backend or sandbox image; a run never mixes them. "
                    "Resume with the --sandbox it started with (runs started before sandboxing ran on the host).",
                    style="yellow",
                ))
            raise typer.Exit(code=1) from error
        _report_reclaim(command_backend)
    else:
        try:
            report = run_reference_coding_benchmark(dataset, verify_container=verify_container, container_image=container_image)
        except (ValueError, RuntimeError) as error:
            console.print(f"[red]Could not run reference coding evaluation:[/] {error}")
            raise typer.Exit(code=1) from error
    if output is not None:
        write_coding_report(report, output)
    human_report = render_coding_report(report)
    if human_output is not None:
        human_output.write_text(human_report + "\n", encoding="utf-8")
    console.print(human_report)
    console.print_json(json.dumps(report))
    if live and report.get("run_status") != "completed":
        raise typer.Exit(code=2)


@app.command("compare-coding-reports")
def compare_coding_reports_command(
    report: list[Path] = typer.Argument(..., help="Two or more JSON reports produced by evaluate-coding."),
    common_completed: bool = typer.Option(False, "--common-completed", help="Explicitly compare only tasks completed in every partial run."),
) -> None:
    """Compare M5 reports while rejecting mismatched benchmark conditions."""
    from forge.agent.coding_benchmark import compare_coding_reports

    try:
        comparison = compare_coding_reports([
            json.loads(path.read_text(encoding="utf-8")) for path in report
        ], common_completed=common_completed)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        console.print(f"[red]Could not compare coding reports:[/] {error}")
        raise typer.Exit(code=1) from error
    console.print_json(json.dumps(comparison))
    if not comparison["compatible"]:
        raise typer.Exit(code=2)


@app.command("rescore-coding-reports")
def rescore_coding_reports_command(
    report: list[Path] = typer.Argument(..., help="Completed, container-verified m5-coding-2 live reports from one verifier image."),
    output: Path = typer.Option(..., "--output", help="Write the JSON re-scoring report (never one of the sources)."),
    human_output: Path | None = typer.Option(None, "--human-output", help="Write the human-readable summary."),
    container_image: str = typer.Option("forge-backend:latest", "--container-image", help="Local image; must be the sources' verifier image digest."),
) -> None:
    """Re-score saved m5-coding-2 attempts with m5-coding-3 hidden behavioural checks (no provider calls)."""
    from forge.agent.rescoring import RescoringError, render_rescoring_report, rescore_reports

    if any(output.resolve() == path.resolve() for path in report) or (human_output is not None and any(human_output.resolve() == path.resolve() for path in report)):
        raise typer.BadParameter("An output path may not overwrite a source report", param_hint="--output")
    try:
        result = rescore_reports(report, container_image=container_image)
    except (OSError, json.JSONDecodeError, RescoringError, RuntimeError, ValueError) as error:
        console.print(f"[red]Could not re-score coding reports:[/] {error}")
        raise typer.Exit(code=1) from error
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    text = render_rescoring_report(result)
    if human_output is not None:
        human_output.write_text(text + "\n", encoding="utf-8")
    console.print(text, markup=False, highlight=False)


@app.command("analyze-coding-failures")
def analyze_coding_failures_command(
    report: list[Path] = typer.Argument(..., help="One or more live JSON reports produced by evaluate-coding."),
    output: Path | None = typer.Option(None, "--output", help="Write the full JSON analysis to this path."),
) -> None:
    """Classify every unsuccessful task by failure category and pipeline stage."""
    from forge.agent.failure_analysis import compare_failure_analyses, render_failure_comparison

    try:
        comparison = compare_failure_analyses([
            json.loads(path.read_text(encoding="utf-8")) for path in report
        ])
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as error:
        console.print(f"[red]Could not analyze coding reports:[/] {error}")
        raise typer.Exit(code=1) from error
    if output is not None:
        output.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    console.print(render_failure_comparison(comparison), markup=False, highlight=False)


@app.command("plan")
def plan_command(
    task_text: str = typer.Argument(..., help="Repository task to plan without executing."),
    model: str | None = typer.Option(None, "--model", help="Select a model provider."),
) -> None:
    """Generate and validate a repository-grounded implementation plan."""
    root = resolve_workspace(Path("."))
    settings = ForgeSettings()
    if model:
        settings.default_model = model
    try:
        provider = get_provider(settings.default_model, settings)
        model_name = asyncio.run(_resolve_cli_model_name(settings.default_model, provider, settings))
        prepared = asyncio.run(
            AgentService(root, provider, settings=settings).prepare_implementation_plan(
                AgentTaskRequest(
                    model=model_name,
                    messages=[ChatMessage(role="user", content=task_text)],
                )
            )
        )
    except (ProviderError, WorkspaceError, ValueError) as error:
        console.print(f"[red]Could not prepare plan:[/] {getattr(error, 'public_message', str(error))}")
        raise typer.Exit(code=1) from error
    if prepared.plan is None:
        console.print("[red]Forge rejected the generated plan.[/]")
        for error in prepared.errors:
            console.print(f"[dim]- {error}[/]")
        raise typer.Exit(code=1)
    if prepared.plan.needs_clarification:
        console.print(Panel(Text(prepared.plan.clarification_message()), title="Clarification needed", border_style="cyan"))
        console.print("[dim]Forge needs this answered before it can plan a change; nothing was planned.[/]")
        return
    console.print_json(prepared.plan.model_dump_json(indent=2))
    if prepared.verification_candidates:
        console.print(Panel(Text(json.dumps([item.model_dump() for item in prepared.verification_candidates], indent=2)), title="Suggested checks (not run)"))
    if prepared.repaired:
        console.print("[dim]The initial plan was rejected and corrected once.[/]")
    if prepared.normalizations:
        console.print(Panel(Text("\n".join(prepared.normalizations)), title="Forge corrected the plan's metadata (not the model's own output)", border_style="yellow"))
    console.print("[dim]This plan is advisory; it does not authorize file writes or commands.[/]")


@app.command("checkpoints")
def checkpoints_command(
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    mgr = CheckpointManager(root)
    cps = mgr.list_checkpoints()
    if not cps:
        console.print("[dim]No checkpoints recorded in this workspace.[/]")
        return
    table = Table(title="Workspace Checkpoints")
    table.add_column("Task ID", style="bold cyan")
    table.add_column("Files Modified", style="green")
    for cp in cps:
        table.add_row(cp.task_id, ", ".join(cp.snapshots.keys()))
    console.print(table)


@app.command("rollback")
def rollback_command(
    task_id: str | None = typer.Argument(None, help="Task ID to rollback. If omitted, rolls back the most recent checkpoint."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    mgr = CheckpointManager(root)
    target_id = task_id
    if not target_id:
        cps = mgr.list_checkpoints()
        if not cps:
            console.print("[yellow]No checkpoints recorded to rollback.[/]")
            return
        target_id = cps[0].task_id
    res = mgr.rollback(target_id)
    if res.restored:
        console.print(f"[green]Successfully restored {len(res.restored)} file(s):[/] {', '.join(res.restored)}")
    if res.conflicts:
        console.print(f"[red]Conflicting external changes detected for {len(res.conflicts)} file(s) (not overwritten):[/] {', '.join(res.conflicts)}")
    if not res.restored and not res.conflicts:
        console.print(f"[yellow]No files needed restoration for checkpoint {target_id}.[/]")


@research_app.command("query", hidden=True)
def research_query_command(
    query: str = typer.Argument(..., help="Technical search query for web and documentation research."),
    domain: list[str] | None = typer.Option(None, "--domain", "-d", help="Restrict research to specific domain(s)."),
    limit: int = typer.Option(5, "--limit", "-l", help="Maximum number of sources to retrieve."),
    recency: str | None = typer.Option(None, "--recency", help="Filter by recency (e.g. day, week, month, year)."),
    package: str | None = typer.Option(None, "--package", help="Optional package/framework name."),
    version: str | None = typer.Option(None, "--version", help="Optional version filter."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    if not query or not query.strip():
        console.print("[yellow]Please provide a research query or run 'forge research --help'.[/]")
        raise typer.Exit(code=1)

    root = resolve_workspace(workspace)
    service = ResearchService(root)
    research_query = ResearchQuery(
        query=query.strip(),
        limit=limit,
        domain_restrictions=domain or [],
        recency=recency,
        package=package,
        version=version,
    )

    console.print(
        Panel(
            f"[bold]Query:[/] {query}\n"
            f"[bold]Workspace:[/] {root}\n"
            f"[bold]Limit:[/] {limit}"
            + (f" | [bold]Domain(s):[/] {', '.join(domain)}" if domain else "")
            + (f" | [bold]Version:[/] {version}" if version else ""),
            title="Forge Research",
            border_style="cyan",
        )
    )

    try:
        report = asyncio.run(service.research(research_query))
    except (SearchError, FetcherError, ValueError) as exc:
        msg = getattr(exc, "public_message", str(exc))
        console.print(f"[red]Research failed:[/] {msg}")
        raise typer.Exit(code=1) from exc

    # Sources table
    table = Table(title="Retrieved & Ranked Sources")
    table.add_column("ID", style="bold cyan")
    table.add_column("Title", style="bold")
    table.add_column("Domain", style="green")
    table.add_column("Type", style="dim")
    table.add_column("Version relevance", style="magenta")
    table.add_column("Score", style="yellow")
    table.add_column("Status", style="dim")

    for src in report.sources:
        status_style = "green" if src.retrieval_status == "success" else "red"
        detail = src.retrieval_status
        if src.retrieval_failure_category:
            detail = src.retrieval_failure_category.value.replace("_", " ")
            if src.retrieval_http_status:
                detail += f" (HTTP {src.retrieval_http_status})"
        table.add_row(
            src.source_id,
            src.page_title[:45],
            src.domain,
            src.source_type.replace("_", " "),
            src.version_relevance.replace("_", " "),
            f"{src.relevance_score:.1f}",
            f"[{status_style}]{detail} / {'content verified' if src.evidence_basis == 'content_verified' else 'metadata only'}[/{status_style}]",
        )
    console.print(table)

    console.print(f"Research status: {report.status.value}")
    for warning in report.warnings:
        console.print(Text(warning, style="yellow"))

    if report.verified_facts:
        facts_panel = Panel(
            "\n".join(f"• {f}" for f in report.verified_facts),
            title="Reported Facts (claim verification not available)",
            border_style="green",
        )
        console.print(facts_panel)

    if report.conflicting_sources:
        conflicts_text = "\n".join(f"• {c.get('issue')}" for c in report.conflicting_sources)
        console.print(Panel(conflicts_text, title="Identified Conflicts", border_style="yellow"))

    console.print(f"[dim]Research ID: {report.research_id}[/]")


@research_app.command("evaluate")
def research_evaluate_command(
    case: list[str] | None = typer.Option(None, "--case", help="Benchmark case ID; repeat to select a subset."),
    k: int = typer.Option(5, "--k", min=1, help="Ranking cutoff for @K metrics."),
    output: Path | None = typer.Option(None, "--output", help="Write deterministic JSON results to this path."),
    baseline: Path | None = typer.Option(None, "--baseline", help="Compare against a saved JSON evaluation."),
) -> None:
    """Evaluate offline research fixtures; no search provider or credential is used."""
    try:
        result = evaluate_benchmark(case_ids=set(case) if case else None, k=k)
        if baseline:
            with baseline.open(encoding="utf-8") as handle:
                result["baseline_comparison"] = compare_baseline(result, json.load(handle))
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]Research evaluation failed:[/] {exc}")
        raise typer.Exit(code=1) from exc

    metrics = result["metrics"]
    table = Table(title=f"Research Benchmark ({result['case_count']} cases; offline)")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="green")
    for name, value in metrics.items():
        table.add_row(name.replace("_", " "), "not measured" if value is None else str(value))
    console.print(table)
    if output:
        console.print(f"[green]JSON results:[/] {output}")
    if "baseline_comparison" in result:
        console.print("Baseline deltas: " + json.dumps(result["baseline_comparison"], sort_keys=True))
    mismatch_count = metrics.get("retrieval_status_mismatch_count", 0)
    if mismatch_count:
        console.print(f"[yellow]Fixture retrieval-status mismatches: {mismatch_count}[/]")
    console.print("[dim]Offline fixtures report discovery/ranking, retrieval, evidence eligibility, version labels, and citation boundaries separately; see JSON limitations.[/]")


@research_app.command("evaluate-live")
def research_evaluate_live_command(
    output: Path = typer.Option(..., "--output", help="Write live observations and human review template as JSON."),
    judge: bool = typer.Option(False, "--judge", help="Enable model-assisted answer/judgment calls; may use network and incur model-provider costs."),
    judge_provider: str = typer.Option("openrouter", "--judge-provider", help="Model provider used only with --judge: ollama, gemini, or openrouter."),
    judge_model: str = typer.Option("recursive/flint-v1.1:free", "--judge-model", help="Model used only with --judge for answer generation and judging."),
    no_judge: bool = typer.Option(False, "--no-judge", help="Deprecated compatibility flag; collect observations without model calls."),
    fresh: bool = typer.Option(False, "--fresh", help="Refetch pages instead of using cached documents."),
    cases_file: Path | None = typer.Option(None, "--cases-file", help="Validated local JSON cases; defaults to Forge's three cases."),
    human_review: Path | None = typer.Option(None, "--human-review", help="Attach human review fields from an existing JSON report."),
) -> None:
    """Run public search/reference observations; --judge additionally calls a model and may cost money."""
    try:
        service = ResearchService(Path.cwd(), refresh_cache=fresh)
        judging = judge and not no_judge
        provider = get_provider(judge_provider, service.settings) if judging else None
        cases = load_live_cases(cases_file) if cases_file else None
        result = asyncio.run(evaluate_live(
            service, cases=cases or LIVE_QUERIES,
            provider=provider, model=judge_model if judging else None,
            case_set_id=f"file:{cases_file.name}" if cases_file else "forge-default-v1",
            refresh_cache=fresh,
        ))
        result["judge_provider"] = judge_provider if judging else None
        if human_review:
            previous = json.loads(human_review.read_text(encoding="utf-8"))
            old_cases = {c["id"]: c for c in previous["cases"]}
            for case in result["cases"]:
                old = old_cases.get(case["id"], {})
                review = old.get("answer_review", {})
                if review.get("reviewer") and review["reviewer"] != "llm_judge":
                    case["model_answer_review"] = case["answer_review"]
                    case["answer_review"] = review
                old_sources = {s["url"]: s for s in old.get("sources", [])}
                for source in case["sources"]:
                    old_review = old_sources.get(source["url"], {}).get("review", {})
                    if old_review and old_review.get("reviewer") != "llm_judge" and any(old_review.get(key) is not None for key in ("relevance_grade", "authority", "freshness", "notes")):
                        source["model_review"] = source["review"]
                        source["review"] = old_review
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, SearchError) as exc:
        console.print(f"[red]Live evaluation failed:[/] {exc}")
        raise typer.Exit(code=1) from exc
    cases = result["cases"]
    returned = sum(len(c["sources"]) for c in cases)
    eligible = sum(s["evidence_eligible"] for c in cases for s in c["sources"])
    judged_sources = [s["review"] for c in cases for s in c["sources"] if isinstance(s["review"].get("relevance_grade"), (int, float))]
    confidences = [c["answer_review"]["confidence"] for c in cases if c["answer_review"].get("confidence") is not None]
    console.print(f"Live observations: {output}")
    console.print(f"Mode: {result['evaluation_mode']}; network calls: {result['cases_requested']} search requests and up to {result['cases_requested']} safe reference fetches.")
    console.print(f"Retrieval: {eligible}/{returned} evidence-eligible; known-target hit rate: {result['known_target_hit_rate']}")
    console.print(f"Answer quality: {sum(c['answer_review']['correctness'] == 'correct' for c in cases)} correct; {sum(c['answer_review']['correctness'] == 'incorrect' for c in cases)} incorrect; {sum(c['answer_review']['correctness'] not in ('correct', 'incorrect') for c in cases)} inconclusive/unjudged")
    console.print(f"Source quality: {len(judged_sources)}/{returned} judged; mean relevance: {sum(s['relevance_grade'] for s in judged_sources) / len(judged_sources):.2f}" if judged_sources else f"Source quality: 0/{returned} judged")
    console.print(f"Mean answer judge confidence: {sum(confidences) / len(confidences):.2f}" if confidences else "Mean answer judge confidence: unavailable")
    failed = [c["id"] for c in cases if c["status"] != "completed" or c["answer_review"]["correctness"] in (None, "inconclusive")]
    console.print("Partial, failed or inconclusive cases: " + (", ".join(failed) if failed else "none"))
    for case in cases:
        for diagnostic in case.get("diagnostics", []):
            console.print(f"[yellow]{case['id']} / {diagnostic['stage']}: {diagnostic['message']} ({diagnostic['code']})[/]")


@research_app.command("doctor")
def research_doctor_command(
    live: bool = typer.Option(False, "--live", help="Perform one live provider request; may consume quota."),
) -> None:
    """Check research-provider configuration without exposing credentials."""
    settings = ForgeSettings()
    configured = {
        "brave": settings.brave_search_api_key is not None,
        "tavily": settings.tavily_api_key is not None,
        "searxng": bool(settings.searxng_url),
    }
    table = Table(title="Research Provider Doctor")
    table.add_column("Provider", style="bold cyan")
    table.add_column("Configuration", style="green")
    for name, present in configured.items():
        table.add_row(name, "configured" if present else "not configured")
    table.add_row("selection", settings.search_provider)
    console.print(table)

    if not live:
        console.print("[dim]Configuration only. Use --live to make one bounded provider request (may consume quota).[/]")
        return

    try:
        provider = get_search_provider(settings.model_copy(update={"research_search_timeout_seconds": min(settings.research_search_timeout_seconds, 5.0)}))
        if provider.name in {"mock", "unconfigured"}:
            raise SearchError(
                "No live provider is selected",
                public_message="Select a configured Brave, Tavily, or SearXNG provider before using --live.",
            )
        results = asyncio.run(provider.search(ResearchQuery(query="Forge provider connectivity check", limit=1)))
        console.print(f"[green]Live test succeeded:[/] {provider.name} returned {len(results)} normalized result(s).")
    except SearchError as exc:
        console.print(f"[red]Live test failed:[/] {exc.public_message}")
        raise typer.Exit(code=1) from exc


@research_app.command("fetch")
def research_fetch_command(
    url: str = typer.Argument(..., help="URL of documentation page to retrieve safely."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    service = ResearchService(root)

    console.print(f"[dim]Safely retrieving:[/] {url}")
    try:
        doc = asyncio.run(service.fetch_url(url))
    except (FetcherError, ValueError) as exc:
        msg = getattr(exc, "public_message", str(exc))
        category = getattr(exc, "category", None)
        status = getattr(exc, "http_status", None)
        diagnostic = category.value.replace("_", " ") if category else "request failure"
        if status:
            diagnostic += f" (HTTP {status})"
        console.print(f"[red]Fetch failed:[/] {diagnostic}: {msg}")
        raise typer.Exit(code=1) from exc

    table = Table(title="Retrieved Document Metadata")
    table.add_column("Property", style="bold cyan")
    table.add_column("Value", style="green")
    table.add_row("Title", doc.title)
    table.add_row("Canonical URL", doc.canonical_url)
    table.add_row("Domain", doc.domain)
    table.add_row("Content-Type", doc.content_type)
    table.add_row("Content Hash", doc.content_hash[:16] + "..." if doc.content_hash else "-")
    table.add_row("Status", doc.status)
    table.add_row("Headings Count", str(len(doc.headings)))
    table.add_row("Code Blocks Count", str(len(doc.code_blocks)))
    console.print(table)

    if doc.extracted_text:
        preview = doc.extracted_text[:600]
        console.print(Panel(preview, title="Extracted Content Preview", border_style="dim"))


@research_app.command("show")
def research_show_command(
    research_id: str = typer.Argument(..., help="Research report ID to inspect."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    service = ResearchService(root)
    report = service.get_report(research_id)
    if report is None:
        console.print(f"[red]Research report not found:[/] {research_id}")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold]Query:[/] {report.query.query}\n"
            f"[bold]Status:[/] {report.status.value}\n"
            f"[bold]Created:[/] {report.created_at}\n"
            f"[bold]Summary:[/] {report.summary}",
            title=f"Research Report: {report.research_id}",
            border_style="cyan",
        )
    )

    if report.citations:
        table = Table(title="Citations")
        table.add_column("Citation ID", style="cyan")
        table.add_column("Source", style="green")
        table.add_column("Section", style="dim")
        table.add_column("Excerpt", style="white")
        for cit in report.citations:
            table.add_row(
                cit.citation_id,
                f"{cit.source_title} ({cit.source_id})",
                cit.section_heading or "-",
                cit.relevant_excerpt[:100] + "...",
            )
        console.print(table)


@research_app.command("sources")
def research_sources_command(
    research_id: str = typer.Argument(..., help="Research report ID to list sources for."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    service = ResearchService(root)
    report = service.get_report(research_id)
    if report is None:
        console.print(f"[red]Research report not found:[/] {research_id}")
        raise typer.Exit(code=1)

    table = Table(title=f"Sources for Research: {research_id}")
    table.add_column("ID", style="bold cyan")
    table.add_column("Title", style="bold")
    table.add_column("URL", style="green")
    table.add_column("Type", style="dim")
    table.add_column("Version relevance", style="magenta")
    table.add_column("Score", style="yellow")
    table.add_column("Status", style="dim")
    for src in report.sources:
        detail = src.retrieval_failure_category.value.replace("_", " ") if src.retrieval_failure_category else src.retrieval_status
        if src.retrieval_http_status:
            detail += f" (HTTP {src.retrieval_http_status})"
        table.add_row(
            src.source_id,
            src.page_title[:40],
            src.canonical_url,
            src.source_type,
            src.version_relevance.replace("_", " "),
            f"{src.relevance_score:.1f}",
            f"{detail} / {'content verified' if src.evidence_basis == 'content_verified' else 'metadata only'}",
        )
    console.print(table)


@research_app.command("cache")
def research_cache_command(
    status: bool = typer.Option(False, "--status", help="Show research cache status."),
    clear: bool = typer.Option(False, "--clear", help="Clear all entries from research cache."),
    workspace: Path = typer.Option(Path("."), "-w", "--workspace", help="Path to workspace root."),
) -> None:
    root = resolve_workspace(workspace)
    service = ResearchService(root)

    if clear:
        deleted = service.cache.clear()
        console.print(f"[green]Cleared {deleted} document(s) from research cache.[/]")
        return

    # Default show status
    st = service.cache.status()
    table = Table(title="Research Cache Status")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="green")
    table.add_row("Total Cached Documents", str(st["total_documents"]))
    table.add_row("Total Cache Size", f"{st['total_size_mb']} MB")
    table.add_row("Max Documents Limit", str(st["max_documents_limit"]))
    table.add_row("Max Cache Size Limit", f"{st['max_bytes_limit_mb']} MB")
    table.add_row("Cache TTL", f"{st['ttl_days']} days")
    table.add_row("Expired Documents", str(st["expired_documents"]))
    table.add_row("Oldest Entry", str(st["oldest_entry"] or "-"))
    table.add_row("Newest Entry", str(st["newest_entry"] or "-"))
    console.print(table)
