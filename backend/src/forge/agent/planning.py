"""Provider-neutral, repository-grounded implementation planning models."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_PLAN_STEPS = 12


class PlanValidationError(ValueError):
    """A provider response is not a safe, usable implementation plan."""


class PlanFinding(BaseModel):
    """A concise repository observation or explicitly labelled uncertainty."""

    model_config = ConfigDict(extra="forbid")

    kind: str = Field(pattern=r"^(observed|assumption|uncertainty)$")
    detail: str = Field(min_length=1, max_length=1_000)
    path: str | None = Field(default=None, max_length=1_024)
    symbol: str | None = Field(default=None, max_length=255)


class PlanStep(BaseModel):
    """One small, ordered change or verification action."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^step-[1-9][0-9]*$")
    summary: str = Field(min_length=1, max_length=1_000)
    paths: list[str] = Field(default_factory=list, max_length=12)
    symbols: list[str] = Field(default_factory=list, max_length=20)
    depends_on: list[str] = Field(default_factory=list, max_length=MAX_PLAN_STEPS)
    verification: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("paths")
    @classmethod
    def normalize_paths(cls, values: list[str]) -> list[str]:
        return [_normalize_path(value) for value in values]


class ImplementationPlan(BaseModel):
    """A compact plan whose repository claims can be validated before use."""

    model_config = ConfigDict(extra="forbid")

    task_summary: str = Field(min_length=1, max_length=1_000)
    requirements: list[str] = Field(default_factory=list, max_length=16)
    acceptance_criteria: list[str] = Field(default_factory=list, max_length=16)
    repository_findings: list[PlanFinding] = Field(default_factory=list, max_length=24)
    steps: list[PlanStep] = Field(min_length=1, max_length=MAX_PLAN_STEPS)
    risks: list[str] = Field(default_factory=list, max_length=12)
    assumptions: list[str] = Field(default_factory=list, max_length=12)
    uncertainties: list[str] = Field(default_factory=list, max_length=12)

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
        resolved: set[str] = set()
        while dependencies:
            ready = {step_id for step_id, needs in dependencies.items() if needs <= resolved}
            if not ready:
                raise ValueError("plan step dependencies must not contain a cycle")
            resolved.update(ready)
            for step_id in ready:
                del dependencies[step_id]
        return self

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


def parse_implementation_plan(
    content: str,
    observed_paths: Iterable[str],
    observed_symbols: Iterable[str] | None = None,
) -> ImplementationPlan:
    """Parse strict JSON, including a single Markdown JSON fence for provider compatibility."""
    candidate = content.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL | re.IGNORECASE)
    if match:
        candidate = match.group(1)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise PlanValidationError("Plan response must be a JSON object.") from exc
    if not isinstance(payload, dict):
        raise PlanValidationError("Plan response must be a JSON object.")
    try:
        return ImplementationPlan.model_validate(payload).validate_repository_facts(
            observed_paths, observed_symbols
        )
    except PlanValidationError:
        raise
    except Exception as exc:
        raise PlanValidationError(f"Plan schema is invalid: {exc}") from exc


def _normalize_path(value: str) -> str:
    normalized = value.strip().strip("`'\"").replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.rstrip("/")
