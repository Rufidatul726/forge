import json
import logging
import re
import asyncio
import random
import time
from datetime import datetime
from difflib import get_close_matches
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from forge.model_names import validate_model_name

from forge.agent.dispatcher import ToolDispatcher
from forge.agent.policy import ExecutionPolicy, ExecutionPolicyConfig
from forge.agent.registry import (
    ToolExecutionContext,
    ToolRegistry,
    create_default_registry,
)
from forge.context import CheckpointManager, Workspace, WorkspaceError
from forge.context.workspace import WriteProposal
from forge.config import ForgeSettings, get_settings
from forge.execution import CommandProposal, CommandRunner
from forge.intelligence.context import BuiltContext, TokenBudgetBuilder
from forge.intelligence.retrieval import (
    ContextRetrievalEngine,
    RetrievedContext,
    ScoredFileContext,
)
from forge.intelligence.parsers import get_parser_for_language
from forge.intelligence.scanner import detect_language, is_test_file
from forge.agent.research import ResearchDiagnostics, prepare_research_context, _extract_package_version, task_requires_research
from forge.agent.planning import CompletionAssessment, ImplementationPlan, PlanExecution, PlanPreparationResult, PlanStep, PlanStepState, PlanVerification, PlanValidationError, assess_plan_completion, parse_implementation_plan
from forge.agent.verification import VerificationCandidate, suggest_verification
from forge.research import ResearchService
from forge.providers import ModelProvider
from forge.providers.models import (
    ChatMessage,
    GenerationChunk,
    GenerationRequest,
    GenerationResult,
    ProviderResponse,
    ToolCall,
    ToolDefinition,
    ToolResult,
)

logger = logging.getLogger("forge.agent.service")

MAX_CONTEXT_FILES = 10
MAX_CONTEXT_FILE_CHARS = 12_000
MAX_CONTEXT_CHARS = 60_000
MAX_AGENT_STEPS = 8
MAX_COMMAND_ATTEMPTS = 8
MAX_IDENTICAL_COMMAND_ATTEMPTS = 2
MAX_PLAN_NUDGES = 2
# Overall limit on one streamed answer when the service has no provider time
# budget of its own. Provider HTTP timeouts apply per read, so a stream that
# keeps trickling text would otherwise never end.
DEFAULT_STREAM_BUDGET_SECONDS = 300.0
PLAN_INCOMPLETE_NOTICE = (
    "Forge: the approved plan is not complete. Planned steps or planned "
    "verification did not finish, so this task is not verified as done "
    "regardless of the summary above."
)


def _comparable_text(value: str | None) -> str | None:
    """File text with line endings normalized, for "did this write change anything"."""
    return None if value is None else value.replace("\r\n", "\n")


def _whitespace_only_change(path: str, before: str | None, after: str) -> bool:
    """True when ``after`` differs from ``before`` only in formatting.

    For Python, the text without any whitespace must be identical (so comments
    and string contents are unchanged) and the syntax trees must be equal (so
    re-indentation did not change meaning). For other files only trailing
    whitespace, blank lines and line endings may differ, because indentation
    can carry meaning (YAML, Makefiles).
    """
    if before is None or before == after:
        return False
    if path.endswith(".py"):
        if re.sub(r"\s+", "", before) != re.sub(r"\s+", "", after):
            return False
        try:
            import ast
            return ast.dump(ast.parse(before)) == ast.dump(ast.parse(after))
        except (SyntaxError, ValueError):
            return False
    significant = lambda text: [line.rstrip() for line in text.splitlines() if line.strip()]
    return significant(before) == significant(after)


class PreparedContext(NamedTuple):
    """Context for one read-only task: what was selected, the prompt text, and research state."""

    built: BuiltContext
    text: str
    research: ResearchDiagnostics


class AgentTaskRequest(BaseModel):
    model: str = Field(min_length=1, max_length=255)
    messages: list[ChatMessage] = Field(min_length=1, max_length=32)
    context_paths: list[str] = Field(default_factory=list, max_length=MAX_CONTEXT_FILES)
    session_id: str | None = Field(default=None, min_length=32, max_length=32, pattern=r"^[0-9a-f]+$")
    max_tokens: int = Field(default=1024, gt=0, le=8192)
    research_fresh: bool = False

    @field_validator("model")
    @classmethod
    def model_must_be_safe(cls, value: str) -> str:
        # Clients choose the model per request and Gemini puts it in the URL path.
        return validate_model_name(value)


class AgentToolCall(ToolCall):
    pass


class AgentToolOutcome(BaseModel):
    name: str
    ok: bool
    result: str = Field(max_length=64_000)
    observed_paths: list[str] = Field(default_factory=list)
    reused: bool = False
    plan_step_id: str | None = None
    plan_step_state: str | None = None
    verification_criterion: str | None = None
    verification_status: str | None = None
    # Callers that have a stable verification catalogue (such as the M5
    # benchmark) can attach its ID before a command is dispatched.  Keeping
    # this on the execution record avoids trying to infer identity later from
    # argv text, which is ambiguous when checks are repeated.
    command_id: str | None = None
    command_exit_code: int | None = None
    command_timed_out: bool | None = None
    command_output_truncated: bool = False
    command_status: str | None = None
    # The backend that ran the command, or would have: host or docker, its
    # isolation, the image ID, and the run ID (only for a command that ran).
    command_backend: str | None = None
    command_isolation: str | None = None
    command_image_id: str | None = None
    command_run_id: str | None = None
    # Files the command added, modified or deleted, and new links pointing
    # outside the workspace. None: not run, or the summary was unavailable.
    command_changed_path_count: int | None = None
    command_outside_link_count: int | None = None
    command_argv: list[str] | None = None
    command_cwd: str | None = None
    command_timeout_seconds: float | None = None
    write_changed: bool | None = None
    # False when a successful write left the file as it was when the task
    # started (line endings ignored): bytes may differ, but no work was done.
    write_substantive: bool | None = None
    command_state_before: str | None = None
    command_state_after: str | None = None


class AgentTaskResult(BaseModel):
    generation: ProviderResponse
    workspace_root: str
    context_paths: list[str]
    session_id: str | None = None
    read_only: bool = True
    tool_outcomes: list[AgentToolOutcome] = Field(default_factory=list, exclude=True)
    context_manifest: Any = Field(default=None, exclude=True)
    # Task diagnostics are for the CLI/session workflow; keep the established
    # read-only HTTP response contract unchanged.
    research_diagnostics: dict[str, Any] = Field(default_factory=dict, exclude=True)
    plan_execution: PlanExecution | None = Field(default=None, exclude=True)
    recovery_limit_reached: bool = Field(default=False, exclude=True)
    # Why the tool loop ended: answered, verification_failed,
    # repeated_failed_check, recovery_limit, repeated_tools,
    # inspection_complete, or step_limit.
    stop_reason: str | None = Field(default=None, exclude=True)
    # Forge's evidence-based outcome for a planned run (None without a plan).
    completion: CompletionAssessment | None = Field(default=None, exclude=True)


class AgentService:
    """Build repository context and run bounded repository tasks with native tool calling."""

    def __init__(
        self,
        workspace_root: Path,
        provider: ModelProvider,
        *,
        registry: ToolRegistry | None = None,
        command_runner: CommandRunner | None = None,
        research_service: Any = None,
        max_provider_attempts: int = 3,
        provider_total_budget_seconds: float | None = None,
        provider_request_timeout_seconds: float | None = None,
        provider_observer: Callable[[str, dict[str, Any]], None] | None = None,
        settings: ForgeSettings | None = None,
    ) -> None:
        # The API passes the settings given to create_app; the process-wide
        # settings are only a fallback for callers that have none.
        self._settings = settings or get_settings()
        self._workspace = Workspace(workspace_root)
        self._provider = provider
        self._command_runner = command_runner or CommandRunner(workspace_root)
        self._registry = registry or create_default_registry()
        self._checkpoint_manager = CheckpointManager(workspace_root)
        self._research_service = research_service
        if not 1 <= max_provider_attempts <= 5:
            raise ValueError("Provider retry attempts must be between 1 and 5")
        if provider_total_budget_seconds is not None and provider_total_budget_seconds <= 0:
            raise ValueError("Provider total budget must be positive")
        if provider_request_timeout_seconds is not None and provider_request_timeout_seconds <= 0:
            raise ValueError("Provider request timeout must be positive")
        self._max_provider_attempts = max_provider_attempts
        self._provider_total_budget_seconds = provider_total_budget_seconds
        self._provider_request_timeout_seconds = provider_request_timeout_seconds
        self._provider_deadline: float | None = None
        self.provider_attempts: list[dict[str, Any]] = []
        # Optional durable-evidence hook: called with ("request_started", ...)
        # before each provider request and ("attempt_recorded", entry) after
        # each attempt is appended, so a caller can persist evidence that
        # would otherwise be lost if the process is killed mid-task.
        self._provider_observer = provider_observer

    def _record_provider_attempt(self, entry: dict[str, Any]) -> None:
        self.provider_attempts.append(entry)
        if self._provider_observer is not None:
            self._provider_observer("attempt_recorded", dict(entry))

    async def _generate_with_retry(self, request: GenerationRequest) -> ProviderResponse:
        """Retry only transient provider failures under a total time budget."""
        started = time.monotonic()
        if self._provider_deadline is None and self._provider_total_budget_seconds is not None:
            self._provider_deadline = started + self._provider_total_budget_seconds
        deadline = self._provider_deadline
        retry_count = 0
        from forge.providers.errors import ProviderError, ProviderTimeoutError

        for attempt_index in range(1, self._max_provider_attempts + 1):
            attempt_started = time.monotonic()
            failure: ProviderError | None = None
            try:
                timeout = self._provider_request_timeout_seconds
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ProviderTimeoutError(provider_name=getattr(self._provider, "name", None))
                    timeout = min(timeout, remaining) if timeout is not None else remaining
                if self._provider_observer is not None:
                    self._provider_observer("request_started", {
                        "attempt": attempt_index, "model": request.model,
                        "provider": getattr(self._provider, "name", "unknown"),
                        "started_at": datetime.now().astimezone().isoformat(),
                    })
                generation = self._provider.generate(request)
                response = (
                    await asyncio.wait_for(generation, timeout=timeout)
                    if timeout is not None
                    else await generation
                )
            except asyncio.CancelledError:
                self._record_provider_attempt({
                    "attempt": attempt_index, "category": "cancelled",
                    "provider": getattr(self._provider, "name", "unknown"),
                    "model": request.model, "configuration": None,
                    "elapsed_ms": round((time.monotonic() - attempt_started) * 1000, 1),
                    "retry_count": retry_count, "success": False,
                    "status_code": None, "safe_error": "Provider request was cancelled.",
                })
                raise
            except asyncio.TimeoutError as exc:
                failure = ProviderTimeoutError(
                    provider_name=getattr(self._provider, "name", None),
                    safe_detail="Request exceeded its configured time budget.",
                )
                failure.__cause__ = exc
            except ProviderError as exc:
                failure = exc
            if failure is not None:
                elapsed = (time.monotonic() - attempt_started) * 1000
                self._record_provider_attempt({
                    "attempt": attempt_index,
                    "category": failure.category,
                    "provider": getattr(self._provider, "name", "unknown"),
                    "model": request.model,
                    "configuration": None,
                    "elapsed_ms": round(elapsed, 1),
                    "retry_count": retry_count,
                    "success": False,
                    "status_code": getattr(failure, "status_code", None),
                    "safe_error": failure.public_message,
                })
                if (
                    not failure.retryable
                    or attempt_index >= self._max_provider_attempts
                    or (deadline is not None and time.monotonic() >= deadline)
                ):
                    raise failure
                remaining = deadline - time.monotonic() if deadline is not None else None
                delay = min(0.25 * (2 ** (attempt_index - 1)) + random.uniform(0, 0.25), remaining or 0.25)
                if remaining is not None and (remaining <= 0 or delay >= remaining):
                    raise failure
                await asyncio.sleep(delay)
                retry_count += 1
                continue
            elapsed = (time.monotonic() - attempt_started) * 1000
            self._record_provider_attempt({
                "attempt": attempt_index,
                "category": "success",
                "provider": getattr(self._provider, "name", "unknown"),
                "model": request.model,
                "configuration": None,
                "elapsed_ms": round(elapsed, 1),
                "retry_count": retry_count,
                "success": True,
                "status_code": None,
                "safe_error": None,
                # Provider-neutral: how a response schema was applied, if reported.
                **({"structured_output": response.structured_output} if getattr(response, "structured_output", None) else {}),
            })
            return response
        raise RuntimeError("Provider retry loop ended without a response")

    @property
    def checkpoint_manager(self) -> CheckpointManager:
        return self._checkpoint_manager

    async def prepare_implementation_plan(
        self,
        task: AgentTaskRequest,
        *,
        planning_max_tokens: int = 2048,
    ) -> PlanPreparationResult:
        """Create one validated plan from existing bounded context.

        This is deliberately separate from ``run_autonomous``: a plan is not
        execution authority, and callers must retain the existing approval and
        policy flow before dispatching any mutating tool.
        """
        built_context, context, diagnostics = await self._build_context_with_research(task)
        observed_paths = sorted(self._context_paths(built_context))
        observed_symbols = sorted(self._observed_symbols(observed_paths))
        verification_candidates = suggest_verification(self._workspace, observed_paths)
        # "evidence" here lists source files, not excerpts. Presenting it under
        # that key led small models to copy filenames into finding evidence.
        candidate_refs = [
            {
                "id": f"candidate-{index}",
                "argv": candidate.argv,
                "cwd": candidate.cwd,
                "derived_from_files": candidate.evidence,
                "expected": candidate.expected,
            }
            for index, candidate in enumerate(verification_candidates, 1)
        ]
        symbols_by_path = {path: self._observed_symbols([path]) for path in observed_paths}
        response_schema = ImplementationPlan.grounded_output_schema(
            self._context_excerpts(observed_paths, built_context.prompt_text),
            observed_paths,
            symbols_by_path,
            [ref["id"] for ref in candidate_refs],
        )
        task_payload = json.dumps([m.content for m in task.messages if m.role == "user"], ensure_ascii=True)
        if len(task_payload) > 24_000:
            return PlanPreparationResult(observed_paths=observed_paths, observed_symbols=observed_symbols, errors=["User task exceeds the planning input limit; shorten it before planning."])
        prompt = (
            "Produce a concise implementation plan for the user task. Return ONLY one JSON object. "
            "Use repository paths only from the supplied context; do not invent paths or symbols. "
            "Put facts supported by context in repository_findings with kind 'observed'; put unknowns in "
            "assumptions, uncertainties, or findings with kind 'uncertainty'. Small tasks need few steps. "
            "For external claims use only supplied exact [report_id:citation_id] labels. "
            "First decide whether you have enough information to make the change. A change is specified only if the request, read together with the repository, "
            "determines what the resulting behavior must be; a request that names a goal but not the concrete result (for example a preference, a quality, or an "
            "external system whose protocol is not supplied) is not specified, and choosing one result yourself would be guessing. "
            "List each detail you would have to guess in missing_information. If that list is not empty, set decision to 'clarify', write one focused "
            "clarification_question that would let you proceed, and return no steps. Otherwise leave missing_information empty, set decision to 'proceed', "
            "leave clarification_question empty, and record minor reasonable defaults in assumptions. "
            "Do not ask about a detail the request itself states: for example, when the request says the current behavior is correct and a test is "
            "wrong, the test is what changes. Existing code and tests describe the current behavior, not the requested one: if the request asks for a "
            "change but does not state the new value or behavior (a preference such as 'nicer', or an unspecified external system or credentials), "
            "the change is not specified and you must clarify. "
            "Never settle an unspecified choice by editing an existing test's expected value to match a value you picked; if the request does not "
            "determine the new value, clarify instead. "
            "Scope: a write step's paths are only files whose content must change to satisfy the request. Files you only need to read, or that must "
            "keep working unchanged (including existing tests), belong in repository_findings, not in write steps. Do not modify an existing test "
            "unless the request asks for a test change or the test asserts behavior the request explicitly changes; to confirm behavior, run the "
            "test with a check step that names its candidate. Every step must either write files or run a candidate; do not add review-only steps. "
            "If external evidence is unavailable or version-specific compatibility cannot be established, state that uncertainty. "
            "For each acceptance criterion, bind its criterion-N ID to the steps that actually address that criterion. "
            "Check that every criterion is owned by an appropriate step, rather than repeating criterion-1 for unrelated steps. "
            "When the user requests a test and a relevant repository-derived verification candidate exists, "
            "bind that candidate to the relevant criterion in verification_commands. "
            "Each step either writes files (paths lists the files it writes; no verification_commands) or runs checks (empty paths; verification_commands names a candidate). When a candidate applies, end with one check step that depends on the write steps. Each step ID must be step-1, step-2, and so on. Each path in steps or findings must be an exact "
            "supplied repository path. Every observed repository finding must use the exact detail string 'Observed repository excerpt.' and include exact short excerpts in evidence. Do not put a path or filename in symbol: symbol may contain only an exact item from Observed symbols; omit it for Markdown and prose files when no symbol is listed. Top-level acceptance criteria are numbered criterion-1, criterion-2, and so on in list order. In every step use criterion_ids with those IDs and leave acceptance_criteria empty; Forge resolves the IDs to exact criterion text. In each verification command use criterion_id, not criterion. Use only a repository-derived candidate ID and omit argv/cwd; use an empty verification_commands list if none applies. Never invent a command. Verification entries must be descriptions of checks, not claims that they ran.\n\n"
            "Required JSON shape:\n"
            '{"task_summary":"...","missing_information":[],"decision":"proceed","clarification_question":"","requirements":["..."],"acceptance_criteria":["..."],'
            '"repository_findings":[{"kind":"observed","detail":"...","path":"...","symbol":"...","evidence":["exact excerpt"]}],'
            '"steps":[{"id":"step-1","summary":"...","paths":["..."],"symbols":["..."],'
            '"depends_on":[],"criterion_ids":["criterion-1"],"acceptance_criteria":[],"verification":["..."],"verification_commands":[{"criterion_id":"criterion-1","candidate_id":"candidate-1","description":"..."}]}],"risks":["..."],"assumptions":["..."],"uncertainties":["..."]}\n\n'
            f"User task messages (JSON data): {task_payload}\n\n"
            f"Supplied repository paths: {json.dumps(observed_paths)}\n\n{context}"
            f"\n\nObserved symbols: {json.dumps(observed_symbols)}"
            f"\n\nRepository-derived verification candidates (not run): {json.dumps(candidate_refs)}"
        )
        messages = [
            ChatMessage(role="system", content="You are Forge's planning component. Follow the requested JSON schema exactly."),
            ChatMessage(role="user", content=prompt),
        ]
        errors: list[str] = []
        for attempt in range(2):
            plan = None
            response = await self._generate_with_retry(
                GenerationRequest(
                    model=task.model,
                    messages=messages,
                    # A schema-complete plan can be larger than the concise
                    # answer budget used by the interactive CLI. Keep it
                    # bounded while reserving enough room to close the object.
                    max_tokens=max(task.max_tokens, planning_max_tokens),
                    response_schema=response_schema,
                )
            )
            if response.tool_calls:
                error = "Plan generation must not invoke tools."
            else:
                try:
                    plan = parse_implementation_plan(response.content, observed_paths, observed_symbols, require_decision=True)
                    normalizations = plan.normalize_safe_planner_metadata(symbols_by_path)
                    plan.resolve_criterion_ids()
                    plan.validate_criterion_ownership()
                    plan.resolve_verification_candidates(verification_candidates)
                    plan.validate_verification_candidates(verification_candidates)
                    for finding in plan.repository_findings:
                        if finding.path and finding.symbol and finding.symbol not in symbols_by_path.get(self._normalize_path(finding.path), set()):
                            raise PlanValidationError(f"Symbol {finding.symbol} was not observed in {finding.path}.")
                    for step in plan.steps:
                        if step.paths and step.symbols:
                            path_symbols = set().union(*(symbols_by_path.get(path, set()) for path in step.paths))
                            missing_symbols = set(step.symbols) - path_symbols
                            if missing_symbols:
                                raise PlanValidationError(f"Symbols not observed in paths for {step.id}: {', '.join(sorted(missing_symbols))}.")
                    self._validate_plan_finding_evidence(plan)
                    unsupported_paths = self._unsupported_paths(response.content, set(observed_paths))
                    if unsupported_paths:
                        raise PlanValidationError("Plan text references unobserved paths: " + ", ".join(unsupported_paths))
                    labels = re.findall(r"\[([0-9a-f]{16}:[0-9a-f]{8})\]", response.content)
                    invalid_labels = [label for label in labels if label not in diagnostics.available_citations]
                    if invalid_labels or re.search(r"\[S\d+\]", response.content, re.I):
                        raise PlanValidationError("Plan contains an unavailable research citation.")
                    if diagnostics.performed and diagnostics.available_citations and not labels:
                        raise PlanValidationError("Plan omitted the supplied research citations.")
                    if self._has_unsupported_version_claim(response.content, diagnostics):
                        raise PlanValidationError("Plan makes an unsupported version compatibility claim.")
                    if diagnostics.performed and not diagnostics.available_citations and not re.search(r"\b(unavailable|uncertain|unverified|insufficient)\b", response.content, re.I):
                        raise PlanValidationError("Plan must acknowledge unavailable documentation evidence.")
                    return PlanPreparationResult(
                        plan=plan,
                        observed_paths=observed_paths,
                        observed_symbols=observed_symbols,
                        errors=errors,
                        repaired=attempt == 1,
                        normalizations=normalizations,
                        verification_candidates=verification_candidates,
                    )
                except PlanValidationError as exc:
                    error = str(exc)
            errors.append(error)
            if attempt == 0:
                excerpt_hints = []
                if plan is not None and "evidence was not found" in error:
                    for finding in plan.repository_findings:
                        if finding.kind != "observed" or not finding.path or finding.path not in observed_paths:
                            continue
                        try:
                            lines = self._workspace.read_text(finding.path).splitlines()
                        except (WorkspaceError, ValueError) as exc:
                            logger.debug("Skipping unreadable plan finding path: %s", type(exc).__name__)
                            continue
                        # Offer only complete, bounded lines that were actually
                        # supplied in context; the normal validator still runs.
                        lines = [line for line in lines if 8 <= len(line) <= 200 and line in built_context.prompt_text][:500]
                        for excerpt in finding.evidence:
                            for excerpt_line in excerpt.splitlines()[:4]:
                                for candidate in get_close_matches(excerpt_line[:200], lines, n=1, cutoff=0.6):
                                    excerpt_hints.append({"path": finding.path, "excerpt": candidate})
                excerpt_hints = excerpt_hints[:4]
                ownership_hint = ""
                if plan is not None and "not owned by any step" in error:
                    owned = {criterion for step in plan.steps for criterion in step.acceptance_criteria}
                    unowned = [
                        f"criterion-{index}"
                        for index, criterion in enumerate(plan.acceptance_criteria, 1)
                        if criterion not in owned
                    ]
                    write_ids = [step.id for step in plan.steps if step.paths]
                    next_id = f"step-{len(plan.steps) + 1}"
                    templates = []
                    if candidate_refs:
                        for criterion_id in unowned:
                            templates.append(json.dumps({
                                "id": next_id, "summary": "Run the focused check.", "paths": [], "symbols": [],
                                "depends_on": write_ids, "criterion_ids": [criterion_id], "verification": [],
                                "verification_commands": [{"criterion_id": criterion_id, "candidate_id": candidate_refs[0]["id"], "description": "Run the repository-derived check."}],
                            }))
                    ownership_hint = (
                        f" Unowned criteria: {json.dumps(unowned)}. Keep the existing steps. For each unowned criterion, "
                        "either add its ID to the criterion_ids of the write step that addresses it"
                        + (", or, if running a check satisfies it, append a check step shaped like: " + " ".join(templates) if templates else "")
                        + "."
                    )
                messages.extend([
                    ChatMessage(role="assistant", content=response.content or "(no plan returned)"),
                    ChatMessage(role="user", content=(
                        f"The proposed plan was rejected: {error}{ownership_hint} Return one corrected JSON object only. "
                        f"Allowed repository paths are exactly: {json.dumps(observed_paths)}. "
                        f"Observed symbols are exactly: {json.dumps(observed_symbols)}. "
                        f"Repository-derived verification candidates are exactly: {json.dumps(candidate_refs)}. "
                        f"Exact source-line suggestions (copy only if relevant): {json.dumps(excerpt_hints)}. "
                        "Do not invent a command, excerpt, symbol, acceptance criterion, path, or candidate. Empty lists are valid. "
                        "This rejection is about the plan's structure or repository references, not information the user must supply: "
                        "correct the plan, and do not turn this rejection into a question for the user."
                    )),
                ])
        return PlanPreparationResult(
            observed_paths=observed_paths,
            observed_symbols=observed_symbols,
            errors=errors,
            repaired=True,
            verification_candidates=verification_candidates,
        )

    async def run_autonomous(
        self,
        task: AgentTaskRequest,
        *,
        approve_write: Callable[[WriteProposal], bool],
        approve_command: Callable[[CommandProposal], bool],
        policy: ExecutionPolicy = ExecutionPolicy.NORMAL,
        policy_config: ExecutionPolicyConfig | None = None,
        max_steps: int = MAX_AGENT_STEPS,
        on_plan: Callable[[str], None] | None = None,
        approved_plan: ImplementationPlan | None = None,
        approve_revision: Callable[[ImplementationPlan], bool] | None = None,
        command_state_observer: Callable[[], str | None] | None = None,
        command_id_resolver: Callable[[list[str], str], str | None] | None = None,
        additional_verification_candidates: list[VerificationCandidate] | None = None,
    ) -> AgentTaskResult:
        if not 1 <= max_steps <= MAX_AGENT_STEPS:
            raise ValueError(f"Agent steps must be between 1 and {MAX_AGENT_STEPS}")

        active_policy = policy_config or ExecutionPolicyConfig(policy=policy)
        built_context, context, research_diagnostics = await self._build_context_with_research(task)
        plan_execution: PlanExecution | None = None
        if approved_plan is not None:
            observed_paths = self._context_paths(built_context)
            approved_plan.validate_repository_facts(observed_paths, self._observed_symbols(sorted(observed_paths)))
            approved_plan.validate_verification_candidates(
                [*suggest_verification(self._workspace, sorted(observed_paths)), *(additional_verification_candidates or [])]
            )
            self._validate_plan_finding_evidence(approved_plan)
            plan_execution = PlanExecution.start(approved_plan)
        research_settings = self._settings
        research_package, research_version = _extract_package_version(self._extract_task_text(task))
        task_id = task.session_id or uuid4().hex

        context_obj = ToolExecutionContext(
            workspace=self._workspace,
            command_runner=self._command_runner,
            policy_config=active_policy,
            approve_write=approve_write,
            approve_command=approve_command,
            checkpoint_manager=self._checkpoint_manager,
            task_id=task_id,
            research_service=self._research_service,
            research_calls=1 if research_diagnostics.performed and not research_diagnostics.reused_report else 0,
            research_max_calls=research_settings.agent_research_max_calls,
            research_diagnostics=research_diagnostics,
            research_settings=research_settings,
            research_package=research_package,
            research_version=research_version,
        )
        dispatcher = ToolDispatcher(self._registry, context_obj)

        policy_note = ""
        if active_policy.policy == ExecutionPolicy.PLAN:
            policy_note = "\nYou are in PLAN mode: read-only actions are permitted; write and command actions are forbidden."

        system_message = ChatMessage(
            role="system",
            content=(
                "You are Forge, an autonomous repository assistant. Use native tools only when "
                "needed to inspect the workspace, search text, write files, run allowlisted commands, "
                "or perform external documentation research. Never claim a mutation or command succeeded unless its tool result confirms it. "
                "Before proposing changes, explain the task, relevant files, evidence, version assumptions, uncertainties, proposed changes and verification. "
                "For repository questions, name the repository paths you inspected and distinguish supplied context from files inspected with tools. Name a path as inspected only after a successful repository tool result; context-only paths may be described only as supplied context. "
                "separate verified facts from assumptions, and give concrete verification commands or tests. "
                "For external claims cite the exact report-qualified citation label as [report_id:citation_id]; "
                "Use a separate bracket pair for each citation; cite only excerpts actually supplied. If evidence is insufficient or conflicting, state uncertainty. "
                "If official documentation is unavailable, say so explicitly and do not present community sources as official guidance. "
                "A citation only establishes excerpt provenance, not truth or compatibility. Do not make version-specific claims unless the excerpt directly supports them; explicitly state when documentation is unversioned. "
                "Only propose verification commands using paths observed in repository context or tool results; label unverified commands and assumptions. "
                "Use supplied context before calling tools, and do not repeat an identical read-only tool call. "
                "Ask for clarification if the requested implementation is materially ambiguous or depends on an unspecified external protocol. Do not invent requirements or write placeholder integrations. Preserve existing tests unless the task requires changing them or a test change is necessary for the requested behavior."
                f"{policy_note}\n\n"
                + (self._render_approved_plan(approved_plan) if approved_plan else "")
                + (
                    "\nImplement every planned write with write_file and run each planned verification "
                    "command with run_command. Do not stop at prose when an approved plan requires tools."
                    if approved_plan is not None
                    else ""
                )
                + f"{context}"
            ),
        )
        messages = [system_message, *task.messages]
        if approved_plan is not None:
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "The approved plan is ready. Calling write_file or run_command is how you request approval: Forge shows the user the exact change or command and asks them. Never ask for approval in prose. Implement every planned write with write_file "
                        "and run each planned verification command with run_command. "
                        "Do not return prose-only implementation. If native tool calls are unavailable, reply with only "
                        "JSON tool calls, one object per line, each shaped exactly like "
                        '{"name": "write_file", "arguments": {"path": "...", "content": "..."}}.'
                    ),
                )
            )
        outcomes: list[AgentToolOutcome] = []
        tools = self._registry.get_definitions()
        if approved_plan is not None:
            tools = [tool for tool in tools if tool.name in {"write_file", "run_command"}]
        if plan_execution is not None and approve_revision is not None and active_policy.policy == ExecutionPolicy.NORMAL:
            tools.append(ToolDefinition(name="revise_plan", description="Propose one append-only plan revision as a JSON string; user approval is required.", parameters={"type": "object", "properties": {"plan_json": {"type": "string", "description": "Complete revised implementation plan serialized as JSON."}}, "required": ["plan_json"], "additionalProperties": False}))
            messages.append(ChatMessage(role="user", content="When appropriate, run a relevant baseline check with run_command before writing. If new evidence requires a correction, propose one append-only plan revision with revise_plan. A revision and each subsequent write or command require separate approval. Re-run a relevant check after an approved correction when possible."))
        is_read_only = active_policy.policy == ExecutionPolicy.PLAN
        research_plan_acknowledged = False
        # Replaying the same read-only request cannot reveal new repository
        # state during one task. Memoize it so a model retry does not spend its
        # limited tool turns before it can produce the final synthesis.
        read_only_tool_results: dict[str, Any] = {}
        command_attempts: dict[str, int] = {}
        command_attempt_count = 0
        recovery_limit_reached = False
        revision_attempted = False
        # Re-running a failed command on the same files adds no evidence.
        # ``change_epoch`` advances on every changing write and on any other
        # executed command (which may itself have changed files); a command is
        # not re-run while its last failure is from the current epoch.
        change_epoch = 0
        failed_commands: dict[str, int] = {}
        # A command that passed on the current files would pass again: a
        # re-run adds no evidence and used to exhaust the identical-command
        # limit before other owed checks ran (observed: qwen2.5-coder:7b,
        # failed_verification_recovery, stopped by recovery_limit).
        passed_commands: dict[str, int] = {}
        # Content of each written path when the task started, to tell a write
        # that changed the work from one that rewrote it unchanged.
        initial_contents: dict[str, str | None] = {}
        blocked_repeats = 0
        failure_stop: str | None = None
        failure_detail: str | None = None

        # Record the fixed budget.  If explicitly requested files have all
        # been observed, stop tool use early and reserve the next turn for
        # synthesis; otherwise preserve the existing honest limit behavior.
        tool_step_budget = max_steps
        research_diagnostics.tool_steps_budget = tool_step_budget
        requested_paths = set(self._unsupported_paths(self._extract_task_text(task), set()))
        completed_requested_inspection = False
        plan_nudges = 0
        for _ in range(tool_step_budget):
            plan_steps_completed = plan_execution is not None and all(
                state.state == PlanStepState.COMPLETED for state in plan_execution.steps
            )
            active_tools = tools
            if plan_steps_completed:
                active_tools = (
                    [tool for tool in tools if tool.name == "run_command"]
                    if command_attempt_count == 0
                    else []
                )
            response = await self._generate_with_retry(
                GenerationRequest(
                    model=task.model,
                    messages=messages,
                    max_tokens=task.max_tokens,
                    tools=active_tools,
                    tool_choice=None,
                    # Approved-plan execution follows a fixed contract; greedy
                    # decoding keeps one approved plan from yielding tool calls
                    # on one run and prose on the next.
                    temperature=0 if approved_plan is not None else None,
                )
            )

            tool_calls = list(response.tool_calls)
            if research_diagnostics.performed and response.content:
                labels = re.findall(r"\[([0-9a-f]{16}:[0-9a-f]{8})\]", response.content)
                if research_diagnostics.available_citations:
                    research_plan_acknowledged |= bool(labels) and all(label in research_diagnostics.available_citations for label in labels)
                else:
                    research_plan_acknowledged |= bool(re.search(r"\b(unavailable|uncertain|unverified|insufficient)\b", response.content, re.I))
            # If native tool calls are empty, check for legacy text-based tool calls as fallback
            if not tool_calls and response.content:
                tool_calls.extend(self._parse_legacy_tool_calls(response.content))

            if not tool_calls and plan_execution is not None and plan_nudges < MAX_PLAN_NUDGES:
                remaining = self._remaining_plan_work(plan_execution)
                if remaining:
                    plan_nudges += 1
                    messages.append(ChatMessage(role="assistant", content=response.content or ""))
                    messages.append(ChatMessage(role="user", content=remaining))
                    continue

            if not tool_calls:
                response = await self._repair_research_answer(task, messages, response, research_diagnostics, self._observed_paths(built_context, outcomes), context_paths=self._context_paths(built_context), inspected_paths=self._inspected_paths(outcomes))
                included_paths = [
                    item.path
                    for item in built_context.manifest.included_items
                    if item.path not in {"PROJECT_INSTRUCTIONS", "REPOSITORY_MAP"}
                ]
                stop_reason = "answered"
                # The model stopped calling tools while approved work or
                # planned verification is still owed (after the nudges ran
                # out). Its prose may still claim success; Forge must not
                # present that as completion.
                if plan_execution is not None and self._remaining_plan_work(plan_execution):
                    stop_reason = "plan_incomplete"
                completion = None
                if plan_execution is not None:
                    # State the evidence-based outcome deterministically; the
                    # model's prose may claim more than the tool results show.
                    completion = assess_plan_completion(plan_execution, outcomes, stop_reason=stop_reason)
                    suffix = "\n\n" + completion.notice()[:2_000]
                    if stop_reason == "plan_incomplete":
                        suffix += "\n\n" + PLAN_INCOMPLETE_NOTICE
                    response = GenerationResult(
                        model=response.model,
                        content=(response.content or "").rstrip()[: 64_000 - len(suffix)] + suffix,
                        done=response.done,
                    )
                return AgentTaskResult(
                    generation=response,
                    workspace_root=str(self._workspace.root),
                    context_paths=task.context_paths or included_paths,
                    read_only=is_read_only,
                    tool_outcomes=outcomes,
                    context_manifest=built_context.manifest,
                    research_diagnostics=research_diagnostics.__dict__,
                    plan_execution=plan_execution,
                    stop_reason=stop_reason,
                    completion=completion,
                )

            # Record assistant turn with tool calls
            if on_plan and response.content and any(call.name == "write_file" for call in tool_calls):
                on_plan(response.content)
            messages.append(
                ChatMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=tool_calls,
                )
            )

            # Dispatch each tool call sequentially
            all_repeated = True
            for call in tool_calls:
                command_state_before = None
                command_state_after = None
                planned_step: PlanStep | None = None
                planned_verification: PlanVerification | None = None
                command_id: str | None = None
                command_bindings: list[tuple[PlanStep, PlanVerification]] = []
                write_substantive: bool | None = None
                formatting_only = False
                plan_error: str | None = None
                if plan_execution is not None and call.name == "write_file":
                    path = call.arguments.get("path")
                    planned_step, plan_error = plan_execution.step_for_write(path) if isinstance(path, str) else (None, "The write path is missing from the tool call.")
                elif plan_execution is not None and call.name == "run_command":
                    argv = call.arguments.get("argv")
                    cwd = call.arguments.get("cwd", ".")
                    if isinstance(argv, list) and all(isinstance(item, str) for item in argv) and isinstance(cwd, str):
                        command_bindings = plan_execution.bindings_for_command(argv, cwd)
                        if command_bindings:
                            planned_step, planned_verification = command_bindings[0]
                        if command_id_resolver is not None:
                            try:
                                command_id = command_id_resolver(argv, cwd)
                            except Exception:
                                command_id = None
                tool_key = None
                if call.name in {"list_files", "read_file", "search_text", "search_symbols", "inspect_research"}:
                    tool_key = json.dumps([call.name, call.arguments], sort_keys=True, separators=(",", ":"), default=str)
                reused = tool_key is not None and tool_key in read_only_tool_results
                command_key = None
                repeat_on_unchanged = False
                if call.name == "run_command":
                    command_key = json.dumps([call.arguments.get("argv"), call.arguments.get("cwd", ".")], sort_keys=True, separators=(",", ":"), default=str)
                    repeat_on_unchanged = failed_commands.get(command_key) == change_epoch
                    # Only a bound planned check: its result depends on the
                    # workspace files, unlike an arbitrary command.
                    already_passed = bool(command_bindings) and not repeat_on_unchanged and passed_commands.get(command_key) == change_epoch
                    if not repeat_on_unchanged and not already_passed and (command_attempt_count >= MAX_COMMAND_ATTEMPTS or command_attempts.get(command_key, 0) >= MAX_IDENTICAL_COMMAND_ATTEMPTS):
                        recovery_limit_reached = True
                else:
                    already_passed = False
                skipped_after_stop = failure_stop is not None
                if skipped_after_stop:
                    all_repeated = False
                    tool_result = ToolResult(
                        name=call.name, ok=False,
                        content="Not run: Forge stopped after a failed check; see the earlier result.",
                        command_status="not_executed" if call.name == "run_command" else None,
                    )
                elif repeat_on_unchanged and not recovery_limit_reached:
                    all_repeated = False
                    blocked_repeats += 1
                    tool_result = ToolResult(
                        name=call.name, ok=False, command_status="repeat_blocked",
                        content=(
                            "Not run: this exact command already failed and no file has changed since, so running it again "
                            "would add no evidence. Either request an approved corrective write_file, propose one plan revision "
                            "if that tool is available, or stop and report the failure."
                        ),
                    )
                    if blocked_repeats >= 2:
                        failure_stop = "repeated_failed_check"
                        failure_detail = (
                            f"Command {json.dumps(call.arguments.get('argv'))} failed and was requested again without any "
                            "intervening file change or plan revision."
                        )
                elif recovery_limit_reached:
                    all_repeated = False
                    tool_result = ToolResult(name=call.name, ok=False, content="Command attempt limit reached; no further tools were executed. Verification may be unresolved.", command_status="recovery_limit" if call.name == "run_command" else None)
                elif already_passed:
                    # Not counted against any limit and not new evidence; the
                    # earlier pass on these same files still stands. The turn
                    # continues so the reminder can lead to the owed work.
                    all_repeated = False
                    command_id = None
                    remaining = self._remaining_plan_work(plan_execution) if plan_execution is not None else None
                    tool_result = ToolResult(
                        name=call.name, ok=True, command_status="already_passed",
                        content=(
                            "Not run again: this exact command already passed and no file has changed since, so its "
                            "earlier result still applies. " + (remaining or "Continue with any remaining work or give your final answer.")
                        ),
                    )
                elif call.name == "revise_plan":
                    all_repeated = False
                    try:
                        if revision_attempted:
                            raise PlanValidationError("Plan revision proposal limit reached.")
                        revision_attempted = True
                        if plan_execution is None or approve_revision is None or active_policy.policy != ExecutionPolicy.NORMAL:
                            raise PlanValidationError("Plan revision is not enabled for this task.")
                        if set(call.arguments) != {"plan_json"} or not isinstance(call.arguments["plan_json"], str) or len(call.arguments["plan_json"]) > 32_000:
                            raise PlanValidationError("Plan revision requires one bounded plan_json string.")
                        candidate = ImplementationPlan.model_validate_json(call.arguments["plan_json"])
                        observed = self._observed_paths(built_context, outcomes)
                        candidate.validate_verification_candidates(suggest_verification(self._workspace, sorted(observed)))
                        self._validate_plan_finding_evidence(candidate)
                        for step in candidate.steps:
                            if step.paths and step.symbols:
                                found = set().union(*(self._observed_symbols([path]) for path in step.paths if path in observed))
                                if set(step.symbols) - found:
                                    raise PlanValidationError(f"Symbols not observed in paths for {step.id}.")
                        candidate_text = candidate.model_dump_json()
                        unsupported = self._unsupported_paths(candidate_text, observed)
                        if unsupported:
                            raise PlanValidationError("Revision references unobserved paths: " + ", ".join(unsupported))
                        labels = re.findall(r"\[([0-9a-f]{16}:[0-9a-f]{8})\]", candidate_text)
                        if any(label not in research_diagnostics.available_citations for label in labels) or re.search(r"\[S\d+\]", candidate_text, re.I):
                            raise PlanValidationError("Revision contains an unavailable research citation.")
                        if research_diagnostics.performed and research_diagnostics.available_citations and not labels:
                            raise PlanValidationError("Revision omitted the supplied research citations.")
                        if research_diagnostics.performed and not research_diagnostics.available_citations and not re.search(r"\b(unavailable|uncertain|unverified|insufficient)\b", candidate_text, re.I):
                            raise PlanValidationError("Revision must acknowledge unavailable documentation evidence.")
                        if self._has_unsupported_version_claim(candidate_text, research_diagnostics):
                            raise PlanValidationError("Revision contains an unsupported version claim.")
                        accepted = plan_execution.revise(candidate, observed_paths=observed, observed_symbols=self._observed_symbols(sorted(observed)), approve=approve_revision)
                        tool_result = ToolResult(name=call.name, ok=accepted, content="Plan revision approved; existing tool approval remains required." if accepted else "Plan revision declined; the original plan remains in effect.")
                    except (PlanValidationError, ValueError, TypeError, KeyError) as error:
                        tool_result = ToolResult(name=call.name, ok=False, content=f"Plan revision rejected: {error}"[:64_000])
                elif reused:
                    original = read_only_tool_results[tool_key]
                    tool_result = original.model_copy(update={
                        "content": "Reused result of an identical read-only tool call; no additional inspection was performed.\n" + original.content
                    })
                elif plan_error is not None:
                    all_repeated = False
                    tool_result = ToolResult(name=call.name, ok=False, content=plan_error)
                elif call.name == "write_file" and research_diagnostics.performed and not research_plan_acknowledged:
                    all_repeated = False
                    tool_result = ToolResult(name=call.name, ok=False, content="Before requesting a write, provide a plan citing supplied documentation, or explicitly acknowledge unavailable evidence.")
                else:
                    all_repeated = False
                    if command_key is not None:
                        command_attempt_count += 1
                        command_attempts[command_key] = command_attempts.get(command_key, 0) + 1
                    if call.name == "run_command" and command_state_observer is not None:
                        try:
                            command_state_before = command_state_observer()
                        except Exception:
                            command_state_before = None
                    write_key = None
                    if call.name == "write_file" and plan_execution is not None and isinstance(call.arguments.get("path"), str):
                        write_key = self._normalize_path(call.arguments["path"])
                        if write_key not in initial_contents:
                            initial_contents[write_key] = self._read_optional(write_key)
                    formatting_only = (
                        write_key is not None
                        and isinstance(call.arguments.get("content"), str)
                        and _comparable_text(self._read_optional(write_key)) == _comparable_text(initial_contents[write_key])
                        and _whitespace_only_change(write_key, _comparable_text(initial_contents[write_key]), _comparable_text(call.arguments["content"]))
                    )
                    if formatting_only:
                        # Reformatting a file the request does not need changed
                        # is out of scope; it is not written at all.
                        write_substantive = False
                        tool_result = ToolResult(name=call.name, ok=True, write_changed=False, observed_paths=[write_key], content=(
                            f"No change made: the proposed content for {write_key} differs from the file only in whitespace "
                            "or formatting, so it was not written. Change a file only where the request requires different "
                            "behavior; if this file needs no change, leave it as it is."
                        ))
                    else:
                        tool_result = await dispatcher.dispatch(call)
                    if write_key is not None and tool_result.ok and not formatting_only:
                        write_substantive = _comparable_text(self._read_optional(write_key)) != _comparable_text(initial_contents[write_key])
                        if not write_substantive:
                            tool_result = tool_result.model_copy(update={"content": (
                                f"No change made: {write_key} now has the same content it had when the task started "
                                "(line endings ignored), so this write did not implement anything. Write the change the plan step requires."
                            )})
                    if call.name == "run_command" and command_state_observer is not None:
                        try:
                            command_state_after = command_state_observer()
                        except Exception:
                            command_state_after = None
                    if call.name in {"write_file", "run_command"}:
                        read_only_tool_results.clear()
                    if tool_key is not None:
                        read_only_tool_results[tool_key] = tool_result
                    if call.name == "write_file" and tool_result.ok and tool_result.write_changed is not False:
                        change_epoch += 1
                    elif command_key is not None and tool_result.command_status in {"passed", "nonzero_exit", "timed_out"}:
                        # Only a command that actually ran can have changed
                        # files; any other command conservatively starts a new
                        # epoch for every check except itself.
                        if any(key != command_key for key in failed_commands):
                            change_epoch += 1
                        if tool_result.command_status == "passed":
                            failed_commands.pop(command_key, None)
                            passed_commands[command_key] = change_epoch
                        else:
                            passed_commands.pop(command_key, None)
                            failed_commands[command_key] = change_epoch
                step_state = None
                if tool_result.write_denied and planned_step is not None:
                    # A declined proposal is a review decision, not a failed
                    # operation: the step stays pending for a different
                    # proposal, which needs its own approval.
                    tool_result = tool_result.model_copy(update={"content": tool_result.content + f". Plan step {planned_step.id} remains pending; propose a corrected write_file for it."})
                elif not recovery_limit_reached and not skipped_after_stop and plan_execution is not None and planned_step is not None and call.name == "write_file":
                    step_state = plan_execution.record_write(planned_step, str(call.arguments["path"]), ok=tool_result.ok, result=tool_result.content, substantive=write_substantive is not False, formatting_only=formatting_only)
                    if write_substantive is False and step_state == PlanStepState.PENDING and not formatting_only:
                        tool_result = tool_result.model_copy(update={"content": tool_result.content + f" Plan step {planned_step.id} remains pending."})
                # A call stopped by the attempt limit never ran; it must not
                # replace the last observed result of that check.
                if plan_execution is not None and planned_step is not None and planned_verification is not None and call.name == "run_command" and tool_result.command_status not in {"recovery_limit", "repeat_blocked", "not_executed", "already_passed"}:
                    for bound_step, bound_check in command_bindings:
                        plan_execution.record_verification(bound_step, bound_check, status=tool_result.command_status)
                    if tool_result.command_status in {"nonzero_exit", "timed_out"} and not self._plan_recovery_available(
                        plan_execution, revision_available=any(tool.name == "revise_plan" for tool in tools) and not revision_attempted
                    ):
                        # Every approved write is spent and no revision can be
                        # proposed, so no corrective change is possible: stop
                        # and report instead of re-running the check.
                        failure_stop = "verification_failed"
                        failure_detail = (
                            f"Planned check {json.dumps(planned_verification.argv)} (cwd={planned_verification.cwd}) "
                            + ("timed out" if tool_result.command_status == "timed_out" else f"exited with code {tool_result.command_exit_code}")
                            + " and the approved plan has no remaining write that could correct it."
                        )
                outcomes.append(
                    AgentToolOutcome(
                        name=tool_result.name,
                        ok=tool_result.ok,
                        result=tool_result.content,
                        observed_paths=tool_result.observed_paths,
                        reused=reused,
                        plan_step_id=planned_step.id if planned_step else None,
                        plan_step_state=step_state.value if step_state else None,
                        verification_criterion=planned_verification.criterion if planned_verification else None,
                        verification_status=tool_result.command_status if planned_verification else None,
                        command_id=command_id,
                        command_exit_code=tool_result.command_exit_code,
                        command_timed_out=tool_result.command_timed_out,
                        command_output_truncated=tool_result.command_output_truncated,
                        command_status=tool_result.command_status,
                        command_backend=tool_result.command_backend,
                        command_isolation=tool_result.command_isolation,
                        command_image_id=tool_result.command_image_id,
                        command_run_id=tool_result.command_run_id,
                        command_changed_path_count=tool_result.command_changed_path_count,
                        command_outside_link_count=tool_result.command_outside_link_count,
                        command_argv=call.arguments.get("argv") if call.name == "run_command" and isinstance(call.arguments.get("argv"), list) and all(isinstance(item, str) for item in call.arguments["argv"]) else None,
                        command_cwd=call.arguments.get("cwd", ".") if call.name == "run_command" and isinstance(call.arguments.get("cwd", "."), str) else None,
                        command_timeout_seconds=float(call.arguments.get("timeout_seconds", 30.0)) if call.name == "run_command" and isinstance(call.arguments.get("timeout_seconds", 30.0), (int, float)) and not isinstance(call.arguments.get("timeout_seconds", 30.0), bool) else None,
                        write_changed=tool_result.write_changed,
                        write_substantive=write_substantive,
                        command_state_before=command_state_before,
                        command_state_after=command_state_after,
                    )
                )
                messages.append(
                    ChatMessage(
                        role="tool",
                        content=tool_result.content,
                        name=tool_result.name,
                        tool_call_id=call.id,
                    )
                )

            if failure_stop is not None or recovery_limit_reached:
                break
            if all_repeated:
                research_diagnostics.stopped_for_repeated_tools = True
                break

            research_diagnostics.tool_steps_used += 1
            if plan_execution is None and requested_paths and requested_paths <= self._inspected_paths(outcomes):
                completed_requested_inspection = True
                break

        # Max steps reached: prompt provider for a concise summary without tools
        research_diagnostics.synthesis_reserved = completed_requested_inspection
        research_diagnostics.step_limit_reached = not (research_diagnostics.stopped_for_repeated_tools or completed_requested_inspection or recovery_limit_reached or failure_stop)
        stop_reason = (
            failure_stop or ("recovery_limit" if recovery_limit_reached else "repeated_tools" if research_diagnostics.stopped_for_repeated_tools
                             else "inspection_complete" if completed_requested_inspection else "step_limit")
        )
        if failure_stop is not None:
            stop_note = (
                f"Forge stopped: {failure_detail} Do not claim the task is complete. Report the failure: the failing "
                "command and the relevant output, what was changed, and what correction or decision is needed next. "
            )
        elif recovery_limit_reached:
            stop_note = "The command attempt limit was reached; verification may be unresolved. "
        elif research_diagnostics.stopped_for_repeated_tools:
            stop_note = "Repeated tool requests returned no new information. "
        elif completed_requested_inspection:
            stop_note = "Requested repository inspection is complete; reserve this turn for synthesis. "
        else:
            stop_note = "The tool step limit was reached. "
        final_response = await self._generate_with_retry(
            GenerationRequest(
                model=task.model,
                messages=[
                    *messages,
                    ChatMessage(
                        role="user",
                        content=stop_note + "Return only a concise summary "
                        "of completed work and remaining blocked work, including repository paths inspected and concrete verification commands when available. Cite supplied evidence for external claims; "
                        "otherwise state uncertainty or ask a focused clarification question.",
                    ),
                ],
                max_tokens=task.max_tokens,
            )
        )
        final_response = await self._repair_research_answer(task, messages, final_response, research_diagnostics, self._observed_paths(built_context, outcomes), context_paths=self._context_paths(built_context), inspected_paths=self._inspected_paths(outcomes))
        if failure_stop is not None:
            # State the outcome deterministically; model prose may not.
            final_response = final_response.model_copy(update={"content": (final_response.content or "")[:62_800] + f"\n\nVerification failed; the task is not complete. {failure_detail}"[:1_200]})
        elif recovery_limit_reached:
            final_response = final_response.model_copy(update={"content": (final_response.content or "")[:63_800] + "\n\nCommand attempt limit reached; verification may be unresolved."})
        completion = None
        if plan_execution is not None:
            completion = assess_plan_completion(plan_execution, outcomes, stop_reason=stop_reason)
            notice = completion.notice()[:2_000]
            final_response = final_response.model_copy(update={"content": (final_response.content or "")[: 64_000 - len(notice) - 2] + "\n\n" + notice})
        included_paths = [
            item.path
            for item in built_context.manifest.included_items
            if item.path not in {"PROJECT_INSTRUCTIONS", "REPOSITORY_MAP"}
        ]
        return AgentTaskResult(
            generation=final_response,
            workspace_root=str(self._workspace.root),
            context_paths=task.context_paths or included_paths,
            read_only=is_read_only,
            tool_outcomes=outcomes,
            context_manifest=built_context.manifest,
            research_diagnostics=research_diagnostics.__dict__,
            plan_execution=plan_execution,
            recovery_limit_reached=recovery_limit_reached,
            stop_reason=stop_reason,
            completion=completion,
        )

    async def run_loop(
        self,
        task: AgentTaskRequest,
        *,
        approve_write: Callable[[WriteProposal], bool],
        approve_command: Callable[[CommandProposal], bool],
        policy: ExecutionPolicy = ExecutionPolicy.NORMAL,
        policy_config: ExecutionPolicyConfig | None = None,
        max_steps: int = MAX_AGENT_STEPS,
        approved_plan: ImplementationPlan | None = None,
    ) -> AgentTaskResult:
        return await self.run_autonomous(
            task,
            approve_write=approve_write,
            approve_command=approve_command,
            policy=policy,
            policy_config=policy_config,
            max_steps=max_steps,
            approved_plan=approved_plan,
        )

    @staticmethod
    def _read_only_system_message(context: str) -> ChatMessage:
        """The system prompt shared by the streaming and non-streaming read-only paths."""
        return ChatMessage(
            role="system",
            content=(
                "You are Forge, a read-only repository assistant. Answer using the supplied "
                "workspace context when relevant. Cite supplied external evidence as [report_id:citation_id]; "
                "state uncertainty when evidence is missing or conflicting. Do not claim to have modified files, run "
                "commands, or inspected files that are not included in the context. If official documentation is unavailable, "
                "say so explicitly and do not describe community sources as official guidance.\n\n"
                f"{context}"
            ),
        )

    async def prepare_context(self, task: AgentTaskRequest) -> PreparedContext:
        """Build repository context (and research, when the task needs it) for one task.

        Both the streaming and non-streaming endpoints use this, so the same
        task text drives retrieval whichever one the client calls.
        """
        built_context, context, research_diagnostics = await self._build_context_with_research(task)
        return PreparedContext(built_context, context, research_diagnostics)

    async def run(self, task: AgentTaskRequest) -> AgentTaskResult:
        built_context, context, research_diagnostics = await self.prepare_context(task)
        system_message = self._read_only_system_message(context)
        generation = await self._generate_with_retry(
            GenerationRequest(
                model=task.model,
                messages=[system_message, *task.messages],
                max_tokens=task.max_tokens,
            )
        )
        generation = await self._repair_research_answer(task, [system_message, *task.messages], generation, research_diagnostics, self._observed_paths(built_context, []), context_paths=self._context_paths(built_context), inspected_paths=set())
        included_paths = [
            item.path
            for item in built_context.manifest.included_items
            if item.path not in {"PROJECT_INSTRUCTIONS", "REPOSITORY_MAP"}
        ]
        return AgentTaskResult(
            generation=generation,
            workspace_root=str(self._workspace.root),
            context_paths=task.context_paths or included_paths,
            read_only=True,
            context_manifest=built_context.manifest,
            research_diagnostics=research_diagnostics.__dict__,
        )

    async def stream(
        self, task: AgentTaskRequest, *, prepared: PreparedContext | None = None
    ) -> AsyncIterator[GenerationChunk]:
        """Stream a read-only answer built from the same context as run().

        An answer that draws on external research is generated whole and
        passed through the same citation and path checks as run() before any
        of it is sent: a streamed answer cannot be withdrawn once shown. A
        plain answer streams live, retries transient failures until the first
        chunk arrives, and stops at an overall deadline.
        """
        if prepared is None:
            prepared = await self.prepare_context(task)
        built_context, context, research_diagnostics = prepared
        system_message = self._read_only_system_message(context)
        request = GenerationRequest(
            model=task.model,
            messages=[system_message, *task.messages],
            max_tokens=task.max_tokens,
        )
        if research_diagnostics.performed or not hasattr(self._provider, "stream_generate"):
            generation = await self._generate_with_retry(request)
            if research_diagnostics.performed:
                generation = await self._repair_research_answer(
                    task,
                    [system_message, *task.messages],
                    generation,
                    research_diagnostics,
                    self._observed_paths(built_context, []),
                    context_paths=self._context_paths(built_context),
                    inspected_paths=set(),
                )
            yield GenerationChunk(content=generation.content, done=True, model=generation.model)
            return

        from forge.providers.errors import ProviderError, ProviderTimeoutError

        budget = self._provider_total_budget_seconds or DEFAULT_STREAM_BUDGET_SECONDS
        deadline = time.monotonic() + budget
        provider_name = getattr(self._provider, "name", None)
        for attempt_index in range(1, self._max_provider_attempts + 1):
            started = False
            chunks = aiter(self._provider.stream_generate(request))
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ProviderTimeoutError(
                            provider_name=provider_name,
                            safe_detail="Streaming response exceeded its overall time budget.",
                        )
                    try:
                        chunk = await asyncio.wait_for(anext(chunks), timeout=remaining)
                    except StopAsyncIteration:
                        return
                    except TimeoutError as exc:
                        raise ProviderTimeoutError(
                            provider_name=provider_name,
                            safe_detail="Streaming response exceeded its overall time budget.",
                        ) from exc
                    started = True
                    yield chunk
                    if chunk.done:
                        return
            except ProviderError as failure:
                # Once text has reached the client a retry would repeat it.
                if (
                    started
                    or not failure.retryable
                    or attempt_index >= self._max_provider_attempts
                    or time.monotonic() >= deadline
                ):
                    raise
                delay = min(0.25 * (2 ** (attempt_index - 1)) + random.uniform(0, 0.25), deadline - time.monotonic())
                if delay > 0:
                    await asyncio.sleep(delay)
            finally:
                aclose = getattr(chunks, "aclose", None)
                if aclose is not None:
                    await aclose()

    def _parse_legacy_tool_call(self, content: str) -> ToolCall | None:
        candidates: list[str] = []
        marked = re.findall(
            r"<forge_tool_call>\s*(.*?)\s*</forge_tool_call>",
            content,
            flags=re.DOTALL | re.IGNORECASE,
        )
        candidates.extend(marked)
        fenced = re.findall(r"```(?:json)?\s*(.*?)\s*```", content, flags=re.DOTALL | re.I)
        candidates.extend(fenced)

        for candidate in candidates:
            candidate = candidate.strip()
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            call = self._normalize_legacy_payload(payload)
            if call is not None:
                return call

        try:
            payload = json.loads(content.strip())
        except json.JSONDecodeError:
            return None
        return self._normalize_legacy_payload(payload)

    def _parse_legacy_tool_calls(self, content: str) -> list[ToolCall]:
        """Parse text tool calls, including several bare JSON objects in sequence.

        Some local models emit one JSON object per intended call, separated
        only by whitespace. Accept that form only when the entire content is
        such a sequence and every object is a well-formed call; otherwise fall
        back to the single-call parser. Each call is still dispatched through
        the normal plan, policy, and approval checks.
        """
        text = content.strip()
        decoder = json.JSONDecoder()
        calls: list[ToolCall] = []
        index = 0
        while index < len(text) and len(calls) <= 8:
            try:
                payload, end = decoder.raw_decode(text, index)
            except json.JSONDecodeError:
                calls = []
                break
            call = self._normalize_legacy_payload(payload)
            if call is None:
                calls = []
                break
            calls.append(call)
            index = end
            while index < len(text) and text[index].isspace():
                index += 1
        if len(calls) > 1 and index >= len(text) and len(calls) <= 8:
            return calls
        single = self._parse_legacy_tool_call(content)
        return [single] if single is not None else []

    def _normalize_legacy_payload(self, payload: object) -> ToolCall | None:
        if not isinstance(payload, Mapping):
            return None
        name = payload.get("name", payload.get("tool"))
        arguments = payload.get("arguments", payload.get("args", {}))
        if not isinstance(name, str) or not isinstance(arguments, Mapping):
            return None
        arguments = {
            key: (
                value.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t")
                if isinstance(value, str)
                else value
            )
            for key, value in arguments.items()
        }
        return ToolCall(name=name, arguments=dict(arguments))

    def _extract_task_text(self, task: AgentTaskRequest) -> str:
        return " ".join(
            m.content for m in task.messages if m.role == "user" and m.content
        )

    def _validate_plan_finding_evidence(self, plan: ImplementationPlan) -> None:
        """Ground observed repository claims in an exact inspected-file excerpt.

        This inexpensive check does not decide whether a conclusion follows
        from code.  It prevents a finding from being labelled observed solely
        because its path and symbol happen to exist.
        """
        for finding in plan.repository_findings:
            if finding.kind != "observed":
                continue
            if not finding.path or not finding.evidence:
                raise PlanValidationError("Observed repository findings require a path and exact evidence excerpt.")
            try:
                content = self._workspace.read_text(finding.path)
            except Exception as exc:
                raise PlanValidationError(f"Observed finding path could not be read: {finding.path}.") from exc
            finding.evidence = [
                excerpt.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t")
                for excerpt in finding.evidence
            ]
            missing = [
                excerpt
                for excerpt in finding.evidence
                if excerpt not in content
                and excerpt.replace("\n", "\r\n") not in content
            ]
            if missing:
                raise PlanValidationError(
                    f"Observed finding evidence was not found in {finding.path}: {missing[0][:120]!r}"
                )
            # Require explicit code-style claims in prose to agree with the
            # separately validated structured symbol. This deliberately does
            # not try to infer every natural-language claim.
            claimed_symbols = self._free_text_symbol_claims(finding.detail)
            if any(symbol != finding.symbol for symbol in claimed_symbols):
                raise PlanValidationError(
                    "Repository finding makes an unsupported free-text symbol claim; "
                    "use the matching structured symbol field."
                )

    @staticmethod
    def _free_text_symbol_claims(detail: str) -> list[str]:
        """Extract explicit symbol-kind claims without judging broader semantics."""
        identifier = r"[A-Za-z_$][\w$]*"
        kinds = r"(?:function|class|method|symbol)"
        not_a_name = r"(?:is|was|are|were|has|have|does|do|can|will|should|may|might|to|of|and|or)"
        patterns = (
            rf"\b{kinds}\s+[`'\"]?(?!{not_a_name}\b)({identifier})",
            rf"\b({identifier})\s+{kinds}\b",
        )
        claims: list[str] = []
        for pattern in patterns:
            claims.extend(re.findall(pattern, detail, flags=re.I))
        return claims

    def _context_excerpts(self, paths: list[str], prompt_text: str) -> dict[str, list[str]]:
        """Return exact, bounded source lines that were supplied to the planner."""
        excerpts: dict[str, list[str]] = {}
        for path in paths:
            try:
                content = self._workspace.read_text(path)
            except (WorkspaceError, ValueError) as exc:
                logger.debug("Skipping unreadable context path: %s", type(exc).__name__)
                continue
            lines = []
            for line in content.splitlines():
                line = line.strip()
                if 4 <= len(line) <= 200 and line in prompt_text and line not in lines:
                    lines.append(line)
            if lines:
                excerpts[path] = lines[:200]
        return excerpts

    def _read_optional(self, path: str) -> str | None:
        try:
            return self._workspace.read_text(path)
        except WorkspaceError:
            return None

    @staticmethod
    def _remaining_plan_work(plan_execution: PlanExecution) -> str | None:
        """Describe approved work that no tool result has completed yet.

        This only reminds the model; every write and command still goes
        through the normal plan binding, policy, and approval gates.
        """
        states = {state.step_id: state for state in plan_execution.steps}
        writes = []
        checks = []
        for step in plan_execution.plan.steps:
            state = states[step.id]
            if not step.verification_commands and state.state == PlanStepState.PENDING:
                missing = [path for path in step.paths if path not in state.completed_paths and path not in state.unchanged_paths]
                if missing:
                    writes.append(f"{step.id} ({step.summary}): write_file {', '.join(missing)}")
        for step in plan_execution.plan.steps:
            state = states[step.id]
            for check in step.verification_commands:
                # A pass observed before the planned writes is a baseline, not
                # verification of the change, so the check is still owed.
                if writes or state.verification.get(check.criterion) != "passed":
                    checks.append(f"run_command argv={json.dumps(check.argv)} cwd={json.dumps(check.cwd)}")
        if not writes and not checks:
            return None
        parts = ["The approved plan is not finished. Continue with tool calls, not prose. Calling write_file or run_command is how you request approval: Forge shows the user the exact change or command and asks them. Never ask for approval in prose."]
        if writes:
            parts.append("Pending writes: " + "; ".join(writes) + ".")
        if checks:
            parts.append(("After those writes, run the planned verification: " if writes else "Planned verification not yet passing after the writes: ") + "; ".join(checks) + ". If a check failed, address the reported cause with a pending write or one revise_plan proposal before re-running it.")
        return " ".join(parts)

    @staticmethod
    def _plan_recovery_available(plan_execution: PlanExecution, *, revision_available: bool) -> bool:
        """Whether a failed check can still lead to an approved corrective change.

        A completed write step cannot be written again without a revision, and
        a failed one must be revised, so only a pending write step or an
        unused revision can change the files the check observed.
        """
        if revision_available:
            return True
        states = {state.step_id: state.state for state in plan_execution.steps}
        return any(step.paths and states.get(step.id) == PlanStepState.PENDING for step in plan_execution.plan.steps)

    @staticmethod
    def _render_approved_plan(plan: ImplementationPlan) -> str:
        lines = ["=== APPROVED IMPLEMENTATION PLAN ===", "The plan sequences work only; policy and per-action approval still apply."]
        for step in plan.steps:
            lines.append(f"{step.id}: {step.summary} (paths: {', '.join(step.paths) or 'none'}; depends on: {', '.join(step.depends_on) or 'none'})")
            for check in step.verification_commands:
                lines.append(f"  verification for {step.id}: run_command argv={json.dumps(check.argv)} cwd={json.dumps(check.cwd)} (use exactly these arguments)")
        return "\n".join(lines) + "\n\n"

    def build_context(
        self,
        context_paths: list[str],
        max_token_budget: int = 6000,
        task_text: str | None = None,
    ) -> BuiltContext:
        """Assemble structured, token-budgeted repository context via ContextRetrievalEngine and TokenBudgetBuilder."""
        self.validate_context_paths(context_paths)

        try:
            retrieval = ContextRetrievalEngine(self._workspace.root, workspace=self._workspace)
            retrieved = retrieval.retrieve(
                task_text=task_text or "",
                candidate_paths=context_paths if context_paths else None,
                max_source_files=MAX_CONTEXT_FILES,
            )
        except Exception:
            discovered = self._workspace.discover_context(file_limit=100)
            candidate_files: list[ScoredFileContext] = []
            for cp in context_paths:
                try:
                    content = self._workspace.read_text(cp)
                    candidate_files.append(
                        ScoredFileContext(
                            relative_path=cp,
                            score=50.0,
                            reasons=["Explicitly specified in task context"],
                            content=content,
                            is_test=is_test_file(cp),
                        )
                    )
                except (ValueError, TypeError, AttributeError, SyntaxError):
                    pass
            retrieved = RetrievedContext(
                task=task_text or "",
                instructions=discovered.instructions,
                repo_map_summary="",
                scored_files=candidate_files,
            )

        builder = TokenBudgetBuilder(max_tokens=max_token_budget)
        return builder.build_context(retrieved)

    def validate_context_paths(self, context_paths: list[str]) -> None:
        """Validate explicit context files without performing retrieval.

        HTTP streaming performs this inexpensive preflight before opening an
        SSE response, while actual retrieval remains tied to the session lock.
        """
        for path in context_paths:
            self._workspace._resolve_file(path)

    async def _build_context_with_research(
        self, task: AgentTaskRequest
    ) -> tuple[BuiltContext, str, ResearchDiagnostics]:
        """Reserve a bounded suffix for evidence without admitting unverified text.

        Repository context is built first and retains its established priority
        ordering. Research receives a fixed, documented allocation rather than
        being allowed to crowd out arbitrary repository files.
        """
        settings = self._settings
        task_text = self._extract_task_text(task)
        should_reserve = settings.agent_research_max_calls > 0 and task_requires_research(task_text)
        repository_budget = 6000 - settings.agent_research_context_max_tokens - 32 if should_reserve else 6000
        # Repository scanning and SQLite index reads are blocking; keep them
        # off the event loop so concurrent API requests are not stalled.
        built_context = await asyncio.to_thread(
            self.build_context,
            task.context_paths,
            max_token_budget=max(64, repository_budget),
            task_text=task_text,
        )
        if should_reserve:
            try:
                research_service = self._research_service or ResearchService(self._workspace.root, settings=settings, refresh_cache=task.research_fresh)
                evidence, diagnostics = await prepare_research_context(task_text, research_service, settings, fresh=task.research_fresh)
            except Exception:
                evidence, diagnostics = "", ResearchDiagnostics(performed=True, incomplete_reason="documentation research was unavailable")
        else:
            evidence, diagnostics = "", ResearchDiagnostics(skipped_reason="task appears answerable from repository context" if settings.agent_research_max_calls else "research disabled")
        if evidence:
            context = f"{built_context.prompt_text}\n\n=== EXTERNAL RESEARCH (SEPARATE FROM REPOSITORY CONTEXT) ===\n{evidence}"
        else:
            context = built_context.prompt_text
        if diagnostics.incomplete_reason:
            context += "\n\nExternal research is incomplete or unavailable. Explicitly state remaining uncertainty; do not invent supporting documentation."
        return built_context, context, diagnostics

    @staticmethod
    def _context_paths(built_context: BuiltContext) -> set[str]:
        """Return paths supplied to the model as repository context."""
        return {AgentService._normalize_path(item.path) for item in built_context.manifest.included_items
                if item.path not in {"PROJECT_INSTRUCTIONS", "REPOSITORY_MAP"} and AgentService._normalize_path(item.path)}

    def _observed_symbols(self, observed_paths: list[str]) -> set[str]:
        """Extract conservative definition names from already supplied files.

        This is a planning guard, not a replacement for M3's language-aware
        symbol index. It intentionally accepts only definition-shaped text
        present in the planning context, which prevents a generated plan from
        naming a symbol not actually observed by this task.
        """
        symbols: set[str] = set()
        for path in observed_paths:
            try:
                content = self._workspace.read_text(path)
            except WorkspaceError:
                continue
            parser = get_parser_for_language(detect_language(path))
            if parser is not None:
                try:
                    symbols.update(symbol.name for symbol in parser.parse(path, content).symbols)
                    continue
                except Exception as exc:
                    # Fall back to the definition-shaped regex below.
                    logger.debug("Parser failed for %s: %s", path, type(exc).__name__)
            definition = re.compile(
                r"^\s*(?:async\s+def|def|class|function|interface|type)\s+([A-Za-z_$][\w$]*)"
                r"|^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>",
                re.MULTILINE,
            )
            for match in definition.finditer(content):
                symbols.update(part for part in match.groups() if part)
        return symbols

    @staticmethod
    def _inspected_paths(outcomes: list[AgentToolOutcome]) -> set[str]:
        """Return only paths established by successful tool metadata."""
        return {AgentService._normalize_path(path) for outcome in outcomes if outcome.ok
                for path in outcome.observed_paths if AgentService._normalize_path(path)}

    @staticmethod
    def _observed_paths(built_context: BuiltContext, outcomes: list[AgentToolOutcome]) -> set[str]:
        """Compatibility union of supplied context and successful tool metadata.

        This is intentionally conservative.  It is a final-answer guard, not
        a substitute for the tool dispatcher or a repository-wide scan.
        """
        return AgentService._context_paths(built_context) | AgentService._inspected_paths(outcomes)

    @staticmethod
    def _normalize_path(path: str) -> str:
        """Normalize a repository path without resolving it against the host."""
        value = path.strip().strip("`'\"").replace("\\", "/")
        while value.startswith("./"):
            value = value[2:]
        # Tool paths are workspace-relative, but retain absolute paths verbatim
        # (apart from separators) so an explicitly observed absolute path can
        # only match that exact path, never a similarly named repository file.
        return value.rstrip("/" if value != "/" else "")

    @staticmethod
    def _unsupported_paths(content: str, observed_paths: set[str] | None) -> list[str]:
        if observed_paths is None:
            return []
        # URLs and Markdown link targets are external references, not claims
        # that a repository file was inspected.  Remove them before looking
        # for path-shaped repository references.
        local_content = re.sub(r"https?://[^\s)>\]]+", "", content, flags=re.I)
        candidates = re.findall(
            r"(?<![\w:])(?:[A-Za-z]:[\\/])?(?:[\w.-]+[\\/])+[\w-]+(?:\.[\w-]+)+|(?<![\w./\\-])\b[\w.-]+\.(?:pyi?|tsx?|jsx?|json|md|toml|ya?ml)\b",
            local_content,
            re.I,
        )
        observed = {AgentService._normalize_path(path).casefold() for path in observed_paths}
        return sorted({normalized for candidate in candidates
                       if (normalized := AgentService._normalize_path(candidate)).casefold() not in observed})

    @staticmethod
    def _context_only_inspection_claims(content: str, context_paths: set[str], inspected_paths: set[str]) -> list[str]:
        """Reject only an inspection claim for context supplied without a tool.

        Context is legitimate evidence, but it is not an independently
        inspected tool read.  This narrow wording check intentionally does not
        pretend to validate reasoning about either kind of path.
        """
        context_only = {path.casefold(): path for path in context_paths - inspected_paths}
        claims: list[str] = []
        for sentence in re.split(r"(?<=[.!?])\\s+|\\n+", content):
            if not re.search(r"\b(?:inspect(?:ed|ion)?|read|tool(?:ed)?|opened)\b", sentence, re.I):
                continue
            for path in AgentService._unsupported_paths(sentence, set()):
                if path.casefold() in context_only:
                    claims.append(context_only[path.casefold()])
        return sorted(set(claims))

    @staticmethod
    def _has_unsupported_version_claim(content: str, diagnostics: ResearchDiagnostics) -> bool:
        if not diagnostics.version_compatibility_uncertain:
            return False
        # This only detects a narrow class of affirmative compatibility
        # assertions. It does not pretend to verify general semantic support.
        return bool(re.search(
            r"\b(?:version\s*)?\d+(?:\.\d+){1,3}\b[^.\n]{0,100}\b(?:supports?|compatible|works?|available|introduced|documents?)\b"
            r"|\b(?:supports?|compatible|works?|available|introduced|documents?)\b[^.\n]{0,100}\b(?:version\s*)?\d+(?:\.\d+){1,3}\b",
            content, re.I,
        ))

    @staticmethod
    def _validate_research_answer(response: ProviderResponse, diagnostics: ResearchDiagnostics, observed_paths: set[str] | None = None, *, context_paths: set[str] | None = None, inspected_paths: set[str] | None = None) -> ProviderResponse:
        """Do not present unsupported or invented references as a grounded answer."""
        content = response.content or ""
        diagnostics.repository_inspection_incomplete = False
        diagnostics.unsupported_paths = []
        labels = re.findall(r"\[([0-9a-f]{16}:[0-9a-f]{8})\]", content)
        invalid = [label for label in labels if label not in diagnostics.available_citations]
        diagnostics.rejected_citations.update({label: "not_an_available_provenance_validated_citation" for label in dict.fromkeys(invalid)})
        legacy = re.search(r"\[S\d+\]", content, re.I)
        # A single, short question can ask for the missing implementation
        # choice without pretending that documentation establishes a claim.
        clarification = bool(re.fullmatch(r"\s*(?:what|which|where|how|could|can|would)\b[^\n?!]{0,220}\?\s*", content, re.I))
        diagnostics.used_citations = list(dict.fromkeys(label for label in labels if label in diagnostics.available_citations))
        unsupported_paths = AgentService._unsupported_paths(content, observed_paths)
        context_only_claims = AgentService._context_only_inspection_claims(content, context_paths or set(), inspected_paths or set())
        diagnostics.context_paths = sorted(context_paths or set())
        diagnostics.inspected_paths = sorted(inspected_paths or set())
        diagnostics.context_only_paths = sorted((context_paths or set()) - (inspected_paths or set()))
        unsupported_version = AgentService._has_unsupported_version_claim(content, diagnostics)
        if unsupported_paths:
            diagnostics.repository_inspection_incomplete = True
            diagnostics.unsupported_paths = unsupported_paths
            diagnostics.incomplete_reason = "Repository inspection incomplete: final answer referenced paths not observed in context or tool results."
            return response.model_copy(update={"content": "The answer referenced repository paths that were not inspected or returned by a tool. Inspect those paths before proposing them as implementation or verification targets."})
        if context_only_claims:
            diagnostics.repository_inspection_incomplete = True
            diagnostics.unsupported_paths = context_only_claims
            diagnostics.incomplete_reason = "Repository inspection incomplete: final answer described context-only paths as tool-inspected."
            return response.model_copy(update={"content": "The answer described context-only repository paths as independently inspected. Identify them as supplied context or inspect them with a repository tool first."})
        if unsupported_version:
            diagnostics.version_compatibility_uncertain = True
            diagnostics.incomplete_reason = "Version compatibility uncertainty: supplied evidence is not version-specific."
            return response.model_copy(update={"content": "The supplied documentation evidence is not version-specific, so compatibility with the requested version cannot be verified. Repository analysis may still be used, but do not present this documentation as proof of version compatibility."})
        if diagnostics.performed and (invalid or legacy or (diagnostics.available_citations and not labels and not clarification)):
            diagnostics.incomplete_reason = "Answer omitted valid research citations or used an invalid citation."
            return response.model_copy(update={"content": "Research was performed, but the answer could not be verified against the supplied citation labels. Please refine the task or inspect the research diagnostics before relying on external claims."})
        if diagnostics.performed and not diagnostics.available_citations:
            return response.model_copy(update={"content": content + "\n\nExternal documentation evidence was unavailable; version-specific claims remain unverified."})
        return response

    async def _repair_research_answer(self, task: AgentTaskRequest, messages: list[ChatMessage], response: ProviderResponse, diagnostics: ResearchDiagnostics, observed_paths: set[str] | None = None, *, context_paths: set[str] | None = None, inspected_paths: set[str] | None = None) -> ProviderResponse:
        prior_uncertainty = diagnostics.incomplete_reason
        checked = self._validate_research_answer(response, diagnostics, observed_paths, context_paths=context_paths, inspected_paths=inspected_paths)
        citation_problem = checked.content.startswith("Research was performed, but the answer could not be verified against the supplied citation labels.")
        version_uncertain = diagnostics.version_compatibility_uncertain or bool(prior_uncertainty and "version-specific" in prior_uncertainty)
        version_acknowledged = bool(re.search(r"\b(unverified|uncertain|unversioned|cannot verify|not verified)\b", response.content or "", re.I))
        validation_problem = checked.content != (response.content or "") and (citation_problem or checked.content.startswith(("The answer referenced repository paths", "The supplied documentation evidence")))
        if not validation_problem and (not version_uncertain or version_acknowledged):
            return checked
        # A single no-tools retry avoids dropping an otherwise useful answer.
        # Never accept the repair without passing the same provenance check.
        try:
            allowed_paths = "\n".join(f"- {path}" for path in sorted(observed_paths or set())) or "- (no repository paths were observed)"
            tool_inspected = "\n".join(f"- {path}" for path in sorted(inspected_paths or set())) or "- (none)"
            supplied_only = "\n".join(f"- {path}" for path in sorted((context_paths or set()) - (inspected_paths or set()))) or "- (none)"
            rejected_paths = "\n".join(f"- {path}" for path in diagnostics.unsupported_paths) or "- (none recorded)"
            citation_labels = ", ".join(sorted(diagnostics.available_citations)) or "(no citations available)"
            repaired = await self._generate_with_retry(GenerationRequest(
                model=task.model,
                messages=[*messages, ChatMessage(role="assistant", content=response.content or "No answer was provided."), ChatMessage(role="user", content=(
                    "Your previous answer could not be checked against supplied citation labels. "
                    "Correct it using only exact supplied [report_id:citation_id] labels for external claims, "
                    "Put each citation in its own brackets. Use only the observed repository paths listed below for verification commands; "
                    "do not mention a rejected path or invent another path. A supplied-context path must never be described as tool-inspected.\n"
                    f"Observed repository paths allowed for commands:\n{allowed_paths}\n"
                    f"Tool-inspected repository paths:\n{tool_inspected}\n"
                    f"Supplied-context-only repository paths:\n{supplied_only}\n"
                    f"Rejected path references from the previous answer:\n{rejected_paths}\n"
                    f"Available citation labels: {citation_labels}\n"
                    "If the documentation is not version-specific, explicitly state that requested-version compatibility is unverified and do not claim the source documents that version. "
                    "or ask one concise clarification question. If evidence is insufficient, state uncertainty. "
                    "Do not make unsupported claims or invoke tools."
                ))], max_tokens=task.max_tokens,
            ))
            validated = self._validate_research_answer(repaired, diagnostics, observed_paths, context_paths=context_paths, inspected_paths=inspected_paths)
            if version_uncertain and not re.search(r"\b(unverified|uncertain|unversioned|cannot verify|not verified)\b", validated.content or "", re.I):
                validated = validated.model_copy(update={"content": validated.content + "\n\nThe documentation is not version-specific; compatibility with the requested version remains unverified."})
            if validated.content == repaired.content:
                diagnostics.incomplete_reason = prior_uncertainty
            return validated
        except Exception:
            if version_uncertain and not citation_problem:
                return checked.model_copy(update={"content": checked.content + "\n\nThe documentation is not version-specific; compatibility with the requested version remains unverified."})
            return checked

    def _build_context(
        self,
        context_paths: list[str],
        max_token_budget: int = 6000,
        task_text: str | None = None,
    ) -> str:
        built = self.build_context(
            context_paths,
            max_token_budget=max_token_budget,
            task_text=task_text,
        )
        return built.prompt_text
