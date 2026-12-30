"""Choose the backend that runs approved commands (M6 design §4.10).

Sources, weakest first:
1. The global config, ``~/.forge/config.json``, written by the user:
   ``{"execution": {"backend": "host" | "docker",
                    "sandbox": {"image": "...", "image_id": "sha256:..."}}}``
2. The project config, ``<workspace>/.forge/config.json``. It ships with the
   repository and is untrusted, so it can only tighten: it may select
   ``docker`` but not ``host``, and it cannot choose the image.
3. The CLI flag ``--sandbox host|docker``: the user's explicit choice for this
   run, which overrides both.

The default stays ``host``. A value that names no known backend is an error,
never a silent ``host``: a mistyped ``docker`` must not run commands
unsandboxed. There is no fallback from ``docker`` to ``host`` anywhere.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from forge.execution.commands import ExecutionBackend, HostBackend
from forge.execution.docker_sandbox import DEFAULT_SANDBOX_IMAGE, DockerSandboxBackend, check_image_settings

logger = logging.getLogger("forge.execution")

BackendName = Literal["host", "docker"]
BACKEND_NAMES: tuple[BackendName, ...] = ("host", "docker")


class ExecutionConfigError(ValueError):
    """The execution configuration cannot be applied safely."""


@dataclass(frozen=True)
class ExecutionBackendConfig:
    backend: BackendName = "host"
    image: str = DEFAULT_SANDBOX_IMAGE
    image_id: str | None = None
    # Where the backend choice came from, for display: default, global, project or cli.
    source: str = "default"
    notices: tuple[str, ...] = field(default=())


def default_global_config_path() -> Path:
    return Path.home() / ".forge" / "config.json"


def _read(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        # Same handling as the policy loader: an unreadable file selects
        # nothing. The approval prompt still says which backend runs.
        logger.warning("Failed to read execution configuration from %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def _execution_section(data: dict[str, Any] | None, path: Path) -> dict[str, Any]:
    if data is None or "execution" not in data:
        return {}
    section = data["execution"]
    if not isinstance(section, dict):
        raise ExecutionConfigError(f"'execution' in {path} must be an object")
    return section


def _backend_name(value: object, where: str) -> BackendName:
    if value not in BACKEND_NAMES:
        raise ExecutionConfigError(
            f"Unknown execution backend {value!r} in {where}: use one of {', '.join(BACKEND_NAMES)}"
        )
    return value  # type: ignore[return-value]


def load_execution_backend_config(
    workspace_root: Path | None = None,
    *,
    global_config_path: Path | None = None,
    project_config_path: Path | None = None,
    cli_backend: str | None = None,
) -> ExecutionBackendConfig:
    backend: BackendName = "host"
    source = "default"
    image = DEFAULT_SANDBOX_IMAGE
    image_id: str | None = None
    notices: list[str] = []

    gpath = global_config_path or default_global_config_path()
    global_section = _execution_section(_read(gpath), gpath)
    if "backend" in global_section:
        backend = _backend_name(global_section["backend"], str(gpath))
        source = "global"
    sandbox = global_section.get("sandbox", {})
    if not isinstance(sandbox, dict):
        raise ExecutionConfigError(f"'execution.sandbox' in {gpath} must be an object")
    if "image" in sandbox:
        if not isinstance(sandbox["image"], str):
            raise ExecutionConfigError(f"'execution.sandbox.image' in {gpath} must be a string")
        image = sandbox["image"]
    if sandbox.get("image_id") is not None:
        if not isinstance(sandbox["image_id"], str):
            raise ExecutionConfigError(f"'execution.sandbox.image_id' in {gpath} must be a string")
        image_id = sandbox["image_id"]
    unsupported = sorted(set(sandbox) - {"image", "image_id"})
    if unsupported:
        # Limits and environment passthrough are not configurable yet; say so
        # rather than pretend they were applied.
        notices.append(f"Ignored execution.sandbox settings not supported yet in {gpath}: {', '.join(unsupported)}")

    ppath = project_config_path
    if ppath is None and workspace_root is not None:
        ppath = workspace_root / ".forge" / "config.json"
    if ppath is not None:
        project_section = _execution_section(_read(ppath), ppath)
        if "backend" in project_section:
            project_backend = _backend_name(project_section["backend"], str(ppath))
            if project_backend == "docker":
                backend, source = "docker", "project"
            elif backend != "host":
                notices.append(
                    f"Ignored execution backend 'host' from project config {ppath}: "
                    "project config can select the sandbox but not leave it."
                )
        if set(project_section) - {"backend"}:
            notices.append(
                f"Ignored execution settings from project config {ppath}: "
                "only the global config can choose the sandbox image or its settings."
            )

    if cli_backend is not None:
        backend = _backend_name(cli_backend, "--sandbox")
        source = "cli"

    # Validate the image settings now, whichever backend runs, so a bad global
    # config is reported at once rather than on the first sandboxed command.
    try:
        check_image_settings(image, image_id)
    except ValueError as exc:
        raise ExecutionConfigError(f"{exc} (execution.sandbox in {gpath})") from None

    for notice in notices:
        logger.warning(notice)
    return ExecutionBackendConfig(
        backend=backend, image=image, image_id=image_id, source=source, notices=tuple(notices)
    )


def create_backend(config: ExecutionBackendConfig) -> ExecutionBackend:
    if config.backend == "docker":
        return DockerSandboxBackend(image=config.image, image_id=config.image_id)
    return HostBackend()
