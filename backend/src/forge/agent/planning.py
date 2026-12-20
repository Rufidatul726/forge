"""Provider-neutral, repository-grounded implementation planning models."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from forge.agent.verification import VerificationCandidate


MAX_PLAN_STEPS = 12
_PLAN_INTERNAL_ID = re.compile(r"\b(?:step|criterion|candidate)-[1-9][0-9]*\b", re.IGNORECASE)


class PlanValidationError(ValueError):
    """A provider response is not a safe, usable implementation plan."""


class PlanFinding(BaseModel):
    """A concise repository observation or explicitly labelled uncertainty."""

    model_config = ConfigDict(extra="forbid")

    kind: str = Field(pattern=r"^(observed|assumption|uncertainty)$")
    detail: str = Field(min_length=1, max_length=1_000)
    path: str | None = Field(default=None, max_length=1_024)
    symbol: str | None = Field(default=None, max_length=255)
    evidence: list[str] = Field(default_factory=list, max_length=4)


class PlanVerification(BaseModel):
    """An executable, repository-derived check tied to one acceptance criterion."""

    model_config = ConfigDict(extra="forbid")

    criterion: str = Field(default="", max_length=1_000)
    criterion_id: str | None = Field(default=None, pattern=r"^criterion-[1-9][0-9]*$")
    # Planner output can name a server-provided candidate instead of
    # reconstructing command arguments. Forge resolves that ID before use.
    candidate_id: str | None = Field(default=None, pattern=r"^candidate-[1-9][0-9]*$")
    argv: list[str] = Field(default_factory=list, max_length=64)
    cwd: str = Field(default=".", min_length=1, max_length=1_024)
    description: str = Field(default="", max_length=1_000)

    @field_validator("argv")
    @classmethod
    def command_arguments_must_be_nonempty(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("verification command arguments must not be blank")
        return values

    @model_validator(mode="after")
    def require_exactly_one_command_source(self) -> "PlanVerification":
        if bool(self.candidate_id) == bool(self.argv):
            raise ValueError("verification must provide exactly one of candidate_id or argv")
        if bool(self.criterion_id) == bool(self.criterion):
            raise ValueError("verification must provide exactly one of criterion_id or criterion")
        return self


class PlanStep(BaseModel):
    """One small, ordered change or verification action."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^step-[1-9][0-9]*$")
    summary: str = Field(min_length=1, max_length=1_000)
    paths: list[str] = Field(default_factory=list, max_length=12)
    symbols: list[str] = Field(default_factory=list, max_length=20)
    depends_on: list[str] = Field(default_factory=list, max_length=MAX_PLAN_STEPS)
    # Planner output may reference top-level criteria by server-resolved ID.
    criterion_ids: list[str] = Field(default_factory=list, max_length=16)
    acceptance_criteria: list[str] = Field(default_factory=list, max_length=16)
    verification: list[str] = Field(default_factory=list, max_length=8)
    verification_commands: list[PlanVerification] = Field(default_factory=list, max_length=8)

    @field_validator("paths")
    @classmethod
    def normalize_paths(cls, values: list[str]) -> list[str]:
        return [_normalize_path(value) for value in values]

    @field_validator("criterion_ids")
    @classmethod
    def criterion_ids_must_be_well_formed(cls, values: list[str]) -> list[str]:
        if any(not re.fullmatch(r"criterion-[1-9][0-9]*", value) for value in values):
            raise ValueError("criterion IDs must use the criterion-N form")
        return values

    @model_validator(mode="after")
    def use_one_criterion_representation(self) -> "PlanStep":
        if self.criterion_ids and self.acceptance_criteria:
            raise ValueError("step must provide criterion_ids or acceptance_criteria, not both")
        return self


PlanDecision = Literal["proceed", "clarify"]


class ImplementationPlan(BaseModel):
    """A compact plan whose repository claims can be validated before use.

    Field order is part of the provider contract: a planner states what it
    cannot determine (``missing_information``) and commits to a ``decision``
    before it can emit any step.  A ``clarify`` decision carries a question
    and no steps, so it can never authorize a write or command.
    """

    model_config = ConfigDict(extra="forbid")

    task_summary: str = Field(min_length=1, max_length=1_000)
    missing_information: list[str] = Field(default_factory=list, max_length=8)
    decision: PlanDecision = "proceed"
    clarification_question: str = Field(default="", max_length=1_000)
    requirements: list[str] = Field(default_factory=list, max_length=16)
    acceptance_criteria: list[str] = Field(default_factory=list, max_length=16)
    repository_findings: list[PlanFinding] = Field(default_factory=list, max_length=24)
    steps: list[PlanStep] = Field(default_factory=list, max_length=MAX_PLAN_STEPS)
    risks: list[str] = Field(default_factory=list, max_length=12)
    assumptions: list[str] = Field(default_factory=list, max_length=12)
    uncertainties: list[str] = Field(default_factory=list, max_length=12)

    @property
    def needs_clarification(self) -> bool:
        return self.decision == "clarify"

    def clarification_message(self) -> str:
        """The user-facing response for a ``clarify`` decision."""
        lines = [self.clarification_question.strip()]
        if self.missing_information:
            lines.append("")
            lines.append("Information Forge could not determine from the request or repository:")
            lines.extend(f"- {item}" for item in self.missing_information)
        return "\n".join(lines)

    @classmethod
    def output_schema(cls) -> dict:
        """Return the provider output contract, including parser-required keys.

        Pydantic marks defaulted lists as optional in JSON Schema, but a plan
        response must state every top-level section so an omitted section is
        distinguishable from an intentional empty list.
        """
        schema = cls.model_json_schema()
        schema["required"] = list(schema.get("properties", {}))
        finding = schema.get("$defs", {}).get("PlanFinding", {}).get("properties", {}).get("detail")
        if isinstance(finding, dict):
            # The path, symbol, and exact excerpt provide the repository
            # provenance. Constraining model prose here prevents a local model
            # from adding an unsupported semantic claim to an observed fact.
            finding.clear()
            finding.update({"type": "string", "enum": ["Observed repository excerpt."]})
        return schema

    @classmethod
    def grounded_output_schema(
        cls,
        excerpts_by_path: Mapping[str, Iterable[str]],
        observed_paths: Iterable[str],
        symbols_by_path: Mapping[str, Iterable[str]],
        candidate_ids: Iterable[str],
    ) -> dict:
        """Return ``output_schema`` narrowed to this request's observed facts.

        Providers that enforce the schema during decoding (for example
        Ollama's ``format``) then cannot emit an invented path, symbol,
        candidate ID, or a non-literal excerpt. This only narrows what can be
        produced; every server-side validator still runs on the result.
        """
        schema = cls.output_schema()
        defs = schema.setdefault("$defs", {})
        paths = sorted(dict.fromkeys(_normalize_path(path) for path in observed_paths))
        all_symbols = sorted({symbol for values in symbols_by_path.values() for symbol in values})
        observed_findings: list[dict] = []
        for path in paths:
            excerpts = list(dict.fromkeys(excerpts_by_path.get(path, ())))
            if not excerpts:
                continue
            properties: dict = {
                "kind": {"type": "string", "enum": ["observed"]},
                "detail": {"type": "string", "enum": ["Observed repository excerpt."]},
                "path": {"type": "string", "enum": [path]},
                "evidence": {
                    "type": "array",
                    "items": {"type": "string", "enum": excerpts},
                    "minItems": 1,
                    "maxItems": 4,
                },
            }
            path_symbols = sorted(set(symbols_by_path.get(path, ())))
            if path_symbols:
                properties["symbol"] = {"type": "string", "enum": path_symbols}
            observed_findings.append({
                "type": "object",
                "properties": properties,
                "required": ["kind", "detail", "path", "evidence"],
                "additionalProperties": False,
            })
        unsupported_finding = {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["assumption", "uncertainty"]},
                "detail": {"type": "string", "minLength": 1, "maxLength": 1_000},
            },
            "required": ["kind", "detail"],
            "additionalProperties": False,
        }
        schema["properties"]["repository_findings"] = {
            "type": "array",
            "items": {"anyOf": [*observed_findings, unsupported_finding]},
            "maxItems": 24,
        }
        candidates = sorted(dict.fromkeys(candidate_ids))
        verification_command = {
            "type": "object",
            "properties": {
                "criterion_id": {"type": "string", "pattern": r"^criterion-[1-9][0-9]*$"},
                "candidate_id": {"type": "string", "enum": candidates or ["candidate-1"]},
                "description": {"type": "string", "maxLength": 1_000},
            },
            "required": ["criterion_id", "candidate_id", "description"],
            "additionalProperties": False,
        }
        def step_schema(*, check: bool) -> dict:
            properties = {
                "id": {"type": "string", "pattern": r"^step-[1-9][0-9]*$"},
                "summary": {"type": "string", "minLength": 1, "maxLength": 1_000},
                # A write step names the files it writes; a check step writes
                # nothing and runs one or more repository-derived candidates.
                "paths": (
                    {"type": "array", "maxItems": 0}
                    if check
                    else {"type": "array", "items": {"type": "string", "enum": paths}, "minItems": 1, "maxItems": 12}
                ),
                "symbols": (
                    {"type": "array", "items": {"type": "string", "enum": all_symbols}, "maxItems": 20}
                    if all_symbols and not check
                    else {"type": "array", "maxItems": 0}
                ),
                "depends_on": {"type": "array", "items": {"type": "string", "pattern": r"^step-[1-9][0-9]*$"}, "maxItems": MAX_PLAN_STEPS},
                "criterion_ids": {"type": "array", "items": {"type": "string", "pattern": r"^criterion-[1-9][0-9]*$"}, "minItems": 1, "maxItems": 16},
                "verification": {"type": "array", "items": {"type": "string", "maxLength": 1_000}, "maxItems": 8},
                "verification_commands": (
                    {"type": "array", "items": verification_command, "minItems": 1, "maxItems": 8}
                    if check
                    else {"type": "array", "maxItems": 0}
                ),
            }
            return {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            }

        defs["PlanStep"] = (
            {"anyOf": [step_schema(check=False), step_schema(check=True)]}
            if candidates
            else step_schema(check=False)
        )
        schema["properties"]["steps"] = {
            "type": "array",
            "items": {"$ref": "#/$defs/PlanStep"},
            "minItems": 1,
            "maxItems": MAX_PLAN_STEPS,
        }
        # Branch the whole object on the decision.  Properties are emitted in
        # order, so the planner lists what it cannot determine and commits to
        # proceed/clarify before any step: a clarify branch has no steps at all.
        proceed = {
            "type": "object",
            "properties": {
                **schema["properties"],
                "missing_information": {"type": "array", "maxItems": 0},
                "decision": {"type": "string", "enum": ["proceed"]},
                "clarification_question": {"type": "string", "enum": [""]},
            },
            "required": list(schema["properties"]),
            "additionalProperties": False,
        }
        clarify = {
            "type": "object",
            "properties": {
                **schema["properties"],
                "missing_information": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "maxLength": 1_000},
                    "minItems": 1,
                    "maxItems": 8,
                },
                "decision": {"type": "string", "enum": ["clarify"]},
                "clarification_question": {"type": "string", "minLength": 1, "maxLength": 1_000},
                "steps": {"type": "array", "maxItems": 0},
            },
            "required": list(schema["properties"]),
            "additionalProperties": False,
        }
        return {"$defs": defs, "anyOf": [proceed, clarify]}

    @model_validator(mode="after")
    def validate_decision(self) -> "ImplementationPlan":
        """Keep the decision, its evidence, and its steps consistent.

        These are general rules, not task heuristics: information the plan
        cannot proceed without is ``missing_information`` and forces a
        question; information it can reasonably assume belongs in
        ``assumptions`` and allows a plan.
        """
        if self.decision == "clarify":
            if not self.clarification_question.strip():
                raise ValueError("a clarify decision must include a clarification_question")
            if "?" not in self.clarification_question:
                raise ValueError("clarification_question must ask a question")
            if not self.missing_information:
                raise ValueError("a clarify decision must list the missing_information it needs")
            if self.steps:
                raise ValueError(
                    "a clarify decision must not include steps; nothing is planned until the user answers"
                )
            # The user never sees plan steps, criteria or candidates. A question
            # that cites them restates a Forge validation message, not missing
            # user information (observed: qwen2.5-coder:7b, task multi_file).
            internal = sorted({
                match.group(0)
                for text in (self.clarification_question, *self.missing_information)
                for match in _PLAN_INTERNAL_ID.finditer(text)
            })
            if internal:
                raise ValueError(
                    "a clarify decision must ask the user about the task, not about plan internals "
                    f"({', '.join(internal)}); fix the plan instead, or ask about information only the user has"
                )
            return self
        if self.clarification_question.strip():
            raise ValueError("a proceed decision must leave clarification_question empty")
        if self.missing_information:
            raise ValueError(
                "a proceed decision must leave missing_information empty: move details you can "
                "reasonably assume to assumptions, or choose decision 'clarify' and ask about them"
            )
        if not self.steps:
            raise ValueError("a proceed decision must include at least one step")
        return self

    @model_validator(mode="after")
    def validate_step_graph(self) -> "ImplementationPlan":
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("plan step IDs must be unique")
        expected_ids = [f"step-{index}" for index in range(1, len(ids) + 1)]
        if ids != expected_ids:
            raise ValueError("plan step IDs must be consecutive and ordered from step-1")
        known = set(ids)
        dependencies: dict[str, set[str]] = {}
        for step in self.steps:
            unknown = set(step.depends_on) - known
            if unknown:
                raise ValueError(f"{step.id} depends on unknown steps: {', '.join(sorted(unknown))}")
            if step.id in step.depends_on:
                raise ValueError(f"{step.id} cannot depend on itself")
            dependencies[step.id] = set(step.depends_on)
            valid_ids = {f"criterion-{index}" for index in range(1, len(self.acceptance_criteria) + 1)}
            if set(step.criterion_ids) - valid_ids:
                raise ValueError(f"{step.id} references an unavailable acceptance criterion")
            unknown_criteria = set(step.acceptance_criteria) - set(self.acceptance_criteria)
            if unknown_criteria:
                raise ValueError(
                    f"{step.id} binds unknown acceptance criteria: {', '.join(sorted(unknown_criteria))}"
                )
            for verification in step.verification_commands:
                if verification.criterion_id is not None and verification.criterion_id not in step.criterion_ids:
                    raise ValueError(f"{step.id} verification command must bind an acceptance criterion owned by that step")
                if verification.criterion_id is None and verification.criterion not in step.acceptance_criteria:
                    raise ValueError(
                        f"{step.id} verification command must bind an acceptance criterion owned by that step"
                    )
        resolved: set[str] = set()
        while dependencies:
            ready = {step_id for step_id, needs in dependencies.items() if needs <= resolved}
            if not ready:
                raise ValueError("plan step dependencies must not contain a cycle")
            resolved.update(ready)
            for step_id in ready:
                del dependencies[step_id]
        return self

    def validate_verification_candidates(
        self, candidates: Iterable[VerificationCandidate]
    ) -> "ImplementationPlan":
        """Allow executable checks only when they exactly match observed candidates.

        This is intentionally syntactic: it proves that a planned command came
        from repository-derived evidence, not that its successful exit proves
        the natural-language criterion.
        """
        allowed = {(tuple(item.argv), item.cwd) for item in candidates}
        unsupported = [
            f"{step.id}:{' '.join(check.argv)} (cwd={check.cwd})"
            for step in self.steps
            for check in step.verification_commands
            if (tuple(check.argv), check.cwd) not in allowed
        ]
        if unsupported:
            raise PlanValidationError(
                "Plan verification commands are not repository-derived candidates: "
                + "; ".join(unsupported)
            )
        return self

    def resolve_verification_candidates(
        self, candidates: Iterable[VerificationCandidate]
    ) -> "ImplementationPlan":
        """Resolve planner-selected candidate IDs to exact safe commands.

        The model may choose a candidate ID, but it never supplies the argv or
        cwd used for that choice. Existing explicitly supplied plans may still
        use argv/cwd and are validated by ``validate_verification_candidates``.
        """
        by_id = {f"candidate-{index}": candidate for index, candidate in enumerate(candidates, 1)}
        for step in self.steps:
            for verification in step.verification_commands:
                if verification.candidate_id is None:
                    continue
                candidate = by_id.get(verification.candidate_id)
                if candidate is None:
                    raise PlanValidationError(
                        f"Plan references an unavailable verification candidate: {verification.candidate_id}"
                    )
                verification.argv = list(candidate.argv)
                verification.cwd = candidate.cwd
                verification.candidate_id = None
        return self

    def resolve_criterion_ids(self) -> "ImplementationPlan":
        """Replace planner criterion IDs with the exact top-level text."""
        by_id = {
            f"criterion-{index}": criterion
            for index, criterion in enumerate(self.acceptance_criteria, 1)
        }
        for step in self.steps:
            if not step.criterion_ids:
                if any(verification.criterion_id is not None for verification in step.verification_commands):
                    raise PlanValidationError(
                        f"{step.id} verification command must bind an acceptance criterion owned by that step"
                    )
                continue
            unknown = [criterion_id for criterion_id in step.criterion_ids if criterion_id not in by_id]
            if unknown:
                raise PlanValidationError(
                    "Plan references an unavailable acceptance criterion: " + ", ".join(unknown)
                )
            step.acceptance_criteria = [by_id[criterion_id] for criterion_id in step.criterion_ids]
            for verification in step.verification_commands:
                if verification.criterion_id is None:
                    continue
                if verification.criterion_id not in step.criterion_ids:
                    raise PlanValidationError(
                        f"{step.id} verification command must bind an acceptance criterion owned by that step"
                    )
                criterion = by_id.get(verification.criterion_id)
                if criterion is None:
                    raise PlanValidationError(
                        f"Plan references an unavailable acceptance criterion: {verification.criterion_id}"
                    )
                verification.criterion = criterion
                verification.criterion_id = None
            step.criterion_ids = []
        return self

    def validate_criterion_ownership(self) -> "ImplementationPlan":
        """Require every top-level acceptance criterion to be bound by a step.

        Ownership is structural only: it shows the plan addresses each stated
        criterion somewhere, not that the bound step satisfies it.  A
        clarification request plans nothing, so it owns nothing.
        """
        if self.needs_clarification:
            return self
        owned = {criterion for step in self.steps for criterion in step.acceptance_criteria}
        unowned = [
            f"criterion-{index}"
            for index, criterion in enumerate(self.acceptance_criteria, 1)
            if criterion not in owned
        ]
        if unowned:
            raise PlanValidationError(
                "Acceptance criteria are not owned by any step: " + ", ".join(unowned)
                + ". Add or update a step whose criterion_ids include each one."
            )
        return self

    def normalize_safe_planner_metadata(
        self, symbols_by_path: Mapping[str, Iterable[str]],
    ) -> list[str]:
        """Correct non-executable annotation mistakes and report every change.

        ``symbols`` and criterion ownership describe a plan; neither grants a
        file write or command.  Small local models can name a symbol that exists
        in a different supplied file than the step's paths, or omit a generated
        criterion from the sole write step.  Dropping the former and completing
        the latter for a single-write plan preserves the provider's paths and
        all executable boundaries.  Ambiguous multi-write plans are left for
        the normal repair/validation path.

        The corrections are returned, never applied silently: callers show
        them to the person approving the plan and record them as evidence, so
        a corrected plan is distinguishable from one the model got right.
        """
        notes: list[str] = []
        notes.extend(self._drop_non_executable_steps())
        for step in self.steps:
            if not step.paths or not step.symbols:
                continue
            available = set().union(*(set(symbols_by_path.get(path, ())) for path in step.paths))
            dropped = [symbol for symbol in step.symbols if symbol not in available]
            if dropped:
                step.symbols = [symbol for symbol in step.symbols if symbol in available]
                notes.append(
                    f"{step.id}: removed symbol(s) not present in its paths "
                    f"({', '.join(step.paths)}): {', '.join(dropped)}"
                )

        if self.needs_clarification:
            return notes
        write_steps = [step for step in self.steps if step.paths]
        if len(write_steps) != 1:
            return notes
        owner = write_steps[0]
        valid_ids = [f"criterion-{index}" for index in range(1, len(self.acceptance_criteria) + 1)]
        owned = {criterion_id for step in self.steps for criterion_id in step.criterion_ids}
        added = [criterion_id for criterion_id in valid_ids if criterion_id not in owned]
        if added:
            owner.criterion_ids.extend(added)
            notes.append(f"{owner.id}: assigned unowned acceptance criteria to the only write step: {', '.join(added)}")
        return notes

    def _drop_non_executable_steps(self) -> list[str]:
        """Remove steps that neither write a file nor run a check.

        Such a step ("review the change", "run the tests" with no candidate)
        has no tool result that could ever complete it, so it stayed pending
        forever and kept every dependent step pending too (observed with
        Gemini, whose requests carry no decoding schema). Dropping it removes
        no write, path or command; steps are renumbered and dependencies on it
        are removed. Criteria it owned become unowned and go through the normal
        ownership correction or validation. A plan with no executable step is
        rejected.
        """
        if self.needs_clarification or not self.steps:
            return []
        dropped = [step for step in self.steps if not step.paths and not step.verification_commands]
        if not dropped:
            return []
        if len(dropped) == len(self.steps):
            raise PlanValidationError(
                "Plan has no executable step: each step must write files (paths) or run a "
                "repository-derived verification candidate (verification_commands)."
            )
        dropped_ids = {step.id for step in dropped}
        kept = [step for step in self.steps if step.id not in dropped_ids]
        renumber = {step.id: f"step-{index}" for index, step in enumerate(kept, 1)}
        for step in kept:
            step.id = renumber[step.id]
            step.depends_on = [renumber[item] for item in step.depends_on if item in renumber]
        self.steps = kept
        note = "removed step(s) with no file write and no verification command: " + "; ".join(
            f"{step.id} ({step.summary[:80]})" for step in dropped
        )
        if any(old != new for old, new in renumber.items()):
            note += "; remaining steps renumbered " + ", ".join(f"{old}->{new}" for old, new in renumber.items() if old != new)
        return [note]

    def validate_repository_facts(
        self,
        observed_paths: Iterable[str],
        observed_symbols: Iterable[str] | None = None,
    ) -> "ImplementationPlan":
        """Reject path claims that were not supplied by inspected repository context."""
        observed = {_normalize_path(path).casefold() for path in observed_paths}
        referenced: set[str] = set()
        for finding in self.repository_findings:
            if finding.path:
                referenced.add(_normalize_path(finding.path))
        for step in self.steps:
            referenced.update(step.paths)
        unsupported = sorted(path for path in referenced if path.casefold() not in observed)
        if unsupported:
            raise PlanValidationError(
                "Plan references repository paths not present in inspected context: "
                + ", ".join(unsupported)
            )
        allowed_symbols = (
            {symbol.casefold() for symbol in observed_symbols}
            if observed_symbols is not None
            else None
        )
        referenced_symbols = {
            symbol
            for finding in self.repository_findings
            if finding.symbol
            for symbol in [finding.symbol]
        }
        referenced_symbols.update(symbol for step in self.steps for symbol in step.symbols)
        unsupported_symbols = sorted(
            symbol for symbol in referenced_symbols
            if allowed_symbols is not None and symbol.casefold() not in allowed_symbols
        )
        if unsupported_symbols:
            raise PlanValidationError(
                "Plan references symbols not observed in inspected context: "
                + ", ".join(unsupported_symbols)
            )
        return self


class PlanPreparationResult(BaseModel):
    """Result of bounded planning, including safe diagnostics on rejection."""

    plan: ImplementationPlan | None = None
    observed_paths: list[str] = Field(default_factory=list)
    observed_symbols: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    repaired: bool = False
    # Forge-applied corrections to the provider's plan metadata (see
    # ImplementationPlan.normalize_safe_planner_metadata); empty when none.
    normalizations: list[str] = Field(default_factory=list)
    verification_candidates: list[VerificationCandidate] = Field(default_factory=list)


class PlanStepState(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PlanStepExecution(BaseModel):
    step_id: str
    state: PlanStepState = PlanStepState.PENDING
    completed_paths: list[str] = Field(default_factory=list)
    # Paths resolved without a change: the only proposal for them was a
    # formatting-only rewrite, which Forge refused as out of scope.
    unchanged_paths: list[str] = Field(default_factory=list)
    result: str | None = Field(default=None, max_length=64_000)
    verification: dict[str, str] = Field(default_factory=dict)


class PlanExecution(BaseModel):
    """Observed execution state; only tool results can complete a step."""

    plan: ImplementationPlan
    steps: list[PlanStepExecution]
    revision_count: int = 0

    @classmethod
    def start(cls, plan: ImplementationPlan) -> "PlanExecution":
        if plan.needs_clarification:
            raise PlanValidationError("A clarification request is not executable; ask the user and re-plan.")
        return cls(plan=plan, steps=[PlanStepExecution(step_id=step.id) for step in plan.steps])

    def _state(self, step_id: str) -> PlanStepExecution:
        return next(state for state in self.steps if state.step_id == step_id)

    def revise(
        self,
        candidate: ImplementationPlan,
        *,
        observed_paths: Iterable[str],
        observed_symbols: Iterable[str],
        approve: Callable[[ImplementationPlan], bool],
    ) -> bool:
        """Approve one append-only revision while preserving earlier execution states.

        Prior steps must remain byte-for-byte equivalent. This prevents a
        revision from retroactively relabeling an existing operation or
        removing a dependency. Approval never grants tool permissions.
        """
        if self.revision_count >= 1:
            raise PlanValidationError("Plan revision limit reached.")
        candidate = ImplementationPlan.model_validate(candidate.model_dump())
        candidate.validate_repository_facts(observed_paths, observed_symbols)
        previous = self.plan.steps
        if len(candidate.steps) <= len(previous) or candidate.steps[:len(previous)] != previous:
            raise PlanValidationError("A revision must preserve prior steps and append new steps.")
        old_metadata = self.plan.model_dump(exclude={"steps"})
        new_metadata = candidate.model_dump(exclude={"steps"})
        if old_metadata != new_metadata:
            raise PlanValidationError("A revision must preserve existing plan metadata.")
        if approve(candidate) is not True:
            return False
        self.steps.extend(PlanStepExecution(step_id=step.id) for step in candidate.steps[len(previous):])
        self.plan = candidate
        self.revision_count += 1
        return True

    def step_for_write(self, path: str) -> tuple[PlanStep | None, str | None]:
        path = _normalize_path(path)
        candidates = [step for step in self.plan.steps if path in step.paths]
        if not candidates:
            return None, "The write is not associated with any approved plan step."
        for step in candidates:
            state = self._state(step.id)
            if state.state == PlanStepState.COMPLETED:
                continue
            if state.state != PlanStepState.PENDING:
                return None, f"Plan step {step.id} is {state.state.value}; update the plan before retrying it."
            blocked = [item for item in step.depends_on if self._state(item).state != PlanStepState.COMPLETED]
            if blocked:
                return None, f"Plan step {step.id} is blocked by incomplete dependencies: {', '.join(blocked)}."
            return step, None
        return None, "The write targets a path whose approved plan steps are already complete."

    def record_write(self, step: PlanStep, path: str, *, ok: bool, result: str, substantive: bool = True, formatting_only: bool = False) -> PlanStepState:
        """Record a write; only a write that changed the file can complete a path.

        ``substantive`` is false when the file's content afterwards equals its
        content when the task started (line endings ignored). Such a write did
        no work, so the step stays pending (observed: a "refactor" that
        rewrote the unchanged function and was then reported as done).

        ``formatting_only`` marks a proposal that differed from the file's
        task-start content only in whitespace; Forge did not write it. The
        path is resolved as needing no change, which the completion
        assessment reports and never counts as a change.
        """
        state = self._state(step.id)
        state.result = result
        if not ok:
            state.state = PlanStepState.FAILED
            return state.state
        path = _normalize_path(path)
        if formatting_only:
            if path not in state.unchanged_paths and path not in state.completed_paths:
                state.unchanged_paths.append(path)
        elif not substantive:
            return state.state
        elif path not in state.completed_paths:
            state.completed_paths.append(path)
            if path in state.unchanged_paths:
                state.unchanged_paths.remove(path)
        if set(step.paths) <= set(state.completed_paths) | set(state.unchanged_paths):
            state.state = PlanStepState.COMPLETED
        return state.state

    def step_for_command(self, argv: list[str], cwd: str) -> tuple[PlanStep | None, PlanVerification | None]:
        """Return the unique approved verification binding for an exact command."""
        matches = [
            (step, check)
            for step in self.plan.steps
            for check in step.verification_commands
            if check.argv == argv and check.cwd == cwd
        ]
        return matches[0] if len(matches) == 1 else (None, None)

    def bindings_for_command(self, argv: list[str], cwd: str) -> list[tuple[PlanStep, PlanVerification]]:
        """Every approved verification binding for an exact command.

        One execution is the same evidence for every step that binds the same
        argv and cwd. With only a unique binding, a planner check identical to
        an appended trusted check was never recorded for either step.
        """
        return [
            (step, check)
            for step in self.plan.steps
            for check in step.verification_commands
            if check.argv == argv and check.cwd == cwd
        ]

    def descriptive_step_ids(self) -> set[str]:
        """Steps with nothing executable; no tool result can complete them."""
        return {step.id for step in self.plan.steps if not step.paths and not step.verification_commands}

    def record_verification(self, step: PlanStep, check: PlanVerification, *, status: str | None) -> None:
        # A non-zero/denied/timed-out command never becomes a pass.  The latest
        # observed attempt is retained so recovery and re-verification are visible.
        state = self._state(step.id)
        state.verification[check.criterion] = "passed" if status == "passed" else (status or "not_started")
        if step.paths:
            return
        # A check-only step writes nothing, so its own checks decide it: it is
        # complete once every bound check last passed after its dependencies
        # completed, and reopens if a later run of one of them does not pass.
        dependencies_complete = all(self._state(item).state == PlanStepState.COMPLETED for item in step.depends_on)
        all_passed = all(state.verification.get(item.criterion) == "passed" for item in step.verification_commands)
        if dependencies_complete and all_passed:
            state.state = PlanStepState.COMPLETED
        elif state.state == PlanStepState.COMPLETED:
            state.state = PlanStepState.PENDING


CompletionStatus = Literal["completed", "partially_completed", "blocked", "failed"]
_RAN_STATUSES = frozenset({"passed", "nonzero_exit", "timed_out"})


class CompletionAssessment(BaseModel):
    """Forge's own evidence-based outcome for a planned run.

    Model prose never decides this. ``completed`` requires every executable
    step to be completed by tool results and every planned check's latest
    run to have passed after the last file change.
    """

    status: CompletionStatus
    reasons: list[str] = Field(default_factory=list)
    steps_completed: int = 0
    steps_required: int = 0
    checks_passed_after_last_change: int = 0
    checks_required: int = 0
    substantive_change: bool = False

    def notice(self) -> str:
        label = self.status.replace("_", " ")
        summary = (
            f"Forge outcome: {label}. Steps completed: {self.steps_completed}/{self.steps_required}; "
            f"planned checks passing after the last change: {self.checks_passed_after_last_change}/{self.checks_required}."
        )
        if self.status == "completed":
            notes = [reason for reason in self.reasons if reason.startswith("Left unchanged")]
            return " ".join([summary, *notes])
        return summary + " " + " ".join(self.reasons[:6]) + " The task is not complete."


_FAILED_CHECK_STOPS = frozenset({"verification_failed", "repeated_failed_check"})


def assess_plan_completion(plan_execution: PlanExecution, outcomes: Iterable[object], *, stop_reason: str | None = None) -> CompletionAssessment:
    """Classify a planned run as completed, partially completed, blocked or failed.

    ``outcomes`` are the run's tool outcomes in order (``AgentToolOutcome``).
    A check counts only if its latest executed run passed after the last write
    that changed a file; an earlier pass is a baseline, not verification.
    """
    outcomes = list(outcomes)
    last_change = max(
        (index for index, item in enumerate(outcomes)
         if getattr(item, "name", None) == "write_file" and getattr(item, "ok", False) and getattr(item, "write_changed", None) is True),
        default=-1,
    )
    substantive = any(
        getattr(item, "name", None) == "write_file" and getattr(item, "ok", False)
        and getattr(item, "write_changed", None) is True and getattr(item, "write_substantive", True) is not False
        for item in outcomes
    )
    states = {state.step_id: state for state in plan_execution.steps}
    descriptive = plan_execution.descriptive_step_ids()
    executable = [step for step in plan_execution.plan.steps if step.id not in descriptive]
    reasons: list[str] = []
    pending = [step for step in executable if states[step.id].state != PlanStepState.COMPLETED]
    for step in pending:
        if step.paths:
            resolved = set(states[step.id].completed_paths) | set(states[step.id].unchanged_paths)
            missing = [path for path in step.paths if path not in resolved]
            reasons.append(f"{step.id} ({states[step.id].state.value}) has no completed change to: {', '.join(missing) or ', '.join(step.paths)}.")
    checks = list(dict.fromkeys((tuple(check.argv), check.cwd) for step in executable for check in step.verification_commands))
    passed_after = 0
    failed: list[str] = []
    owed: list[str] = []
    for argv, cwd in checks:
        runs = [
            (index, item) for index, item in enumerate(outcomes)
            if getattr(item, "name", None) == "run_command" and getattr(item, "command_status", None) in _RAN_STATUSES
            and list(getattr(item, "command_argv", None) or []) == list(argv) and (getattr(item, "command_cwd", None) or ".") == cwd
        ]
        rendered = " ".join(argv)
        if not runs or runs[-1][0] < last_change:
            owed.append(rendered)
        elif runs[-1][1].command_status == "passed":
            passed_after += 1
        else:
            failed.append(rendered)
    unchanged = sorted({path for step in executable for path in states[step.id].unchanged_paths})
    if unchanged:
        reasons.append("Left unchanged (only a formatting rewrite was proposed): " + ", ".join(unchanged) + ".")
    writes_planned = any(step.paths for step in executable)
    if failed:
        reasons.append("Planned check(s) failed after the last change: " + "; ".join(failed) + ".")
    if owed:
        reasons.append("Planned check(s) not run after the last change: " + "; ".join(owed) + ".")
    # A step or attempt limit is judged by the evidence it left behind; a
    # failed-check stop is a failure whatever else happened.
    if stop_reason in _FAILED_CHECK_STOPS or failed:
        status: CompletionStatus = "failed"
    elif pending or owed or (writes_planned and not substantive):
        status = "partially_completed" if substantive else "blocked"
    else:
        status = "completed"
    if status != "completed" and stop_reason and stop_reason != "answered":
        reasons.insert(0, f"Run stopped: {stop_reason}.")
    if status == "blocked":
        reasons.append("No file was changed.")
    return CompletionAssessment(
        status=status, reasons=reasons,
        steps_completed=len(executable) - len(pending), steps_required=len(executable),
        checks_passed_after_last_change=passed_after, checks_required=len(checks),
        substantive_change=substantive,
    )


def parse_implementation_plan(
    content: str,
    observed_paths: Iterable[str],
    observed_symbols: Iterable[str] | None = None,
    *,
    require_decision: bool = False,
) -> ImplementationPlan:
    """Parse a plan JSON object, tolerating harmless provider preamble.

    ``require_decision`` makes the planner state its proceed/clarify decision
    explicitly.  Live planning requires it; replaying plans recorded before
    the decision existed keeps the ``proceed`` default and every other check.
    """
    payload = extract_plan_payload(content)
    required = set(PLAN_REQUIRED_FIELDS)
    if require_decision:
        required |= set(PLAN_DECISION_FIELDS)
    missing = sorted(required - payload.keys())
    if missing:
        raise PlanValidationError("Plan is missing required fields: " + ", ".join(missing))
    try:
        return ImplementationPlan.model_validate(payload).validate_repository_facts(
            observed_paths, observed_symbols
        )
    except PlanValidationError:
        raise
    except Exception as exc:
        raise PlanValidationError(f"Plan schema is invalid: {exc}") from exc


PLAN_REQUIRED_FIELDS = ("task_summary", "requirements", "acceptance_criteria", "repository_findings", "steps", "risks", "assumptions", "uncertainties")
PLAN_DECISION_FIELDS = ("missing_information", "decision", "clarification_question")


def extract_plan_payload(content: str) -> dict:
    """Return the plan JSON object in a provider response, as the parser reads it."""
    candidate = content.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL | re.IGNORECASE)
    if match:
        candidate = match.group(1)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        # Some small local models add a one-line acknowledgement despite the
        # prompt. Accept exactly one embedded object; every subsequent schema,
        # provenance, and verification constraint remains unchanged.
        start = candidate.find("{")
        if start < 0:
            raise PlanValidationError("Plan response must be a JSON object.") from exc
        try:
            payload, _ = json.JSONDecoder().raw_decode(candidate[start:])
        except json.JSONDecodeError as embedded_exc:
            raise PlanValidationError("Plan response must be a JSON object.") from embedded_exc
    if not isinstance(payload, dict):
        raise PlanValidationError("Plan response must be a JSON object.")
    return payload


def _normalize_path(value: str) -> str:
    normalized = value.strip().strip("`'\"").replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.rstrip("/")
