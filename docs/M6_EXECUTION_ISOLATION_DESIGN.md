# M6 — Execution Isolation Design

**Status:** Proposed for review. Nothing in this document is implemented yet.
**Date:** 2026-12-30
**Milestone:** M6 — Execution Isolation and Release Readiness
**Scope of this document:** M6.0 (audit and design). It ends with a recommendation for the smallest safe M6.2 implementation.

## 0. Summary

Forge runs commands with the full operating-system permissions of the user who started it. The existing controls (an executable allowlist, no shell, a workspace-relative working directory, a scrubbed environment, an approval prompt, timeouts and output limits) decide *whether* a command runs. Once it runs, nothing limits *what it can do*. `python`, `node`, `npm`, `uv` and `git` are all general-purpose program launchers, so an approved `pytest` run executes repository code that can read `~/.ssh`, reach the network and leave processes behind.

M6 adds an operating-system boundary under the existing policy and approval system. It does not replace that system. The design is:

1. **Policy and approval stay where they are.** `ExecutionPolicyConfig`, `ToolDispatcher` and the approval callbacks keep deciding whether a command may run.
2. **A new `SandboxBackend` interface decides where and how it runs.** The first real backend is a hardened Docker container: one container per command, no network, workspace mounted with `.git` read-only and `.forge` plus credential files masked, no host environment, CPU/memory/PID/time limits, and cleanup that targets the container itself.
3. **The current runner becomes the `host` backend.** It is labelled *unsandboxed* everywhere it appears and stays the default, so the Windows CLI workflow does not change unless the user opts in.
4. **Fail closed.** When a sandboxing backend is selected and cannot run, the command is refused. Forge never falls back to the host on its own.

The audit also found two problems that M6.1 should fix before any sandbox work, because they are outside the approval system entirely (§2.3, A-1 and A-2). Both were reproduced on the development machine.

### Evidence base

Every claim marked **(verified)** was reproduced on the development machine on 2026-12-30: Windows 11 Home, Git 2.47.1, Docker Desktop 29.9.3 with the WSL2 backend, using the local `forge-verifier:m53` image. Probes wrote only marker files under a temporary scratch directory. Claims marked **(by inspection)** come from reading the code and have not been tested. No backend is described as secure here. §6 lists the tests that would have to pass before that can be said.

---

## 1. Execution-path map

### 1.1 Every process Forge starts

| # | Location | What runs | Who chooses argv | Reachable from | Untrusted code executes? |
|---|---|---|---|---|---|
| EP-1 | `execution/commands.py` `CommandRunner.run` (L111) → `_execute` (L146) | Allowlisted executable (`git npm node python python3 pytest ruff uv`) | Model (agent `run_command`) or user (`forge run`) | CLI `forge run`; CLI `--agent` / `--planned` via `agent/registry.py` `_handle_run_command` (L248) | **Yes**: test suites, build scripts, `python -c`, npm lifecycle scripts |
| EP-2 | ~~`execution/commands.py` `_terminate_windows_tree`~~ (removed in M6.1; replaced by `execution/windows_job.py`, which starts no process) | ~~`%SYSTEMROOT%\System32\taskkill.exe /T /F`~~ | Forge (fixed) | Timeout or cancellation of EP-1 on Windows | No |
| EP-3 | `intelligence/scanner.py` `_get_git_metadata` (L254) via GitPython `Repo`, `is_dirty`, `index.diff` | `git` subprocesses (`git diff`, `git cat-file`, …) inside the workspace | Forge (fixed), **configured by the workspace's `.git/config`** | `forge index`, `forge map`, context retrieval in `AgentService` (`agent/service.py` L1470), and therefore the **read-only API routes** `POST /api/v1/agent/tasks[/stream]` | **Yes (verified, A-1)** |
| EP-4 | `cli.py` `diff` (L850) via GitPython `repo.git.diff()` | `git diff` | User | CLI `forge diff` | Yes, through repository git config (same class as EP-3) |
| EP-5 | `agent/coding_benchmark.py` `_run` / `_run_bounded_command` (L641–L700) | Benchmark acceptance/regression argv from the trusted dataset | Dataset (trusted) | `forge evaluate-coding` reference suite | Trusted reference fixtures only |
| EP-6 | `agent/coding_benchmark.py` `isolated_coding_fixture` (L901) + EP-1 | Agent's `run_command` inside a temporary fixture directory | Model | `forge evaluate-coding --live` | **Yes**: model-written code, on the host |
| EP-7 | `agent/coding_benchmark.py` `_bounded_process` (L1095) + Docker verifier (L1300–L1333); `agent/behavioural.py` `run_hidden_checks_in_container[_batch]` (L263, L278) | `docker create/cp/commit/run/rm` | Forge (fixed flags) | `--verify-container` evaluation | Yes, **inside a hardened container** |
| EP-8 | `agent/behavioural.py` `run_hidden_checks_locally` (L235) via `_bounded_run` (L211) | `sys.executable -I -B harness.py snapshot/` | Forge (fixed) | Hidden checks when the container verifier is not selected | **Yes**: model-written snapshot imported on the host |
| EP-9 | `agent/coding_benchmark.py` `_forge_commit`, `_forge_tree_dirty` (L62–L84); `rescoring.py` L72; `reclaim_verifier_resources` (L1129) | `git rev-parse` / `git status` on Forge's own checkout; `docker image inspect`, `docker ps/rm` | Forge (fixed) | Evaluation provenance and cleanup | No (Forge's own repository) |

Nothing else in `backend/src/forge` calls `subprocess`, `asyncio.create_subprocess_*`, `os.system`, `os.popen`, `os.exec*` or `os.spawn*`. The research fetcher makes network requests but starts no processes.

### 1.2 Exposure by entry point

| Entry point | Executes model-chosen commands | Executes repository-controlled code |
|---|---|---|
| CLI `forge run` | No (user-chosen), but runs repository code | Yes (EP-1) |
| CLI `-p --agent`, `--planned` | Yes, after per-command approval in `normal`; without a prompt in `autonomous` when `run_command` is allowed | Yes (EP-1, EP-3) |
| CLI `--plan` / `policy=plan` | No: `run_command` is blocked before approval (`agent/policy.py` L43–L47) | Yes, through EP-3 during context retrieval |
| CLI `forge index`, `map`, `context`, `explain` | No | Yes (EP-3) |
| CLI `evaluate-coding --live` | Yes (EP-6) | Yes (EP-6, EP-8) |
| HTTP API (all routes) | **No.** `run_command` is not reachable from the API, and `docs/ARCHITECTURE.md` states this as an invariant. | **Yes, through EP-3**: the read-only task routes prepare repository context, which runs git with the workspace's configuration. |

### 1.3 How commands are built and checked today (EP-1)

1. **Schema:** `RunCommandArgs` (`agent/schemas.py` L54): `argv` has 1–64 items, `cwd` is at most 1024 characters, `timeout_seconds` is in (0, 300]. Extra fields are rejected.
2. **Policy:** `ToolDispatcher.dispatch` (`agent/dispatcher.py`) calls `ExecutionPolicyConfig.is_permitted`. `plan` blocks the call. `autonomous` blocks it unless `run_command` was granted by the global config or `--allow-tool`. Project config can only tighten the policy (`agent/policy.py` L84–L158).
3. **Argument validation:** `_validate_arguments` (L342) checks count, NUL bytes, UTF-8 encoding, 16 KiB per argument and 64 KiB in total.
4. **Executable resolution:** `_resolve_executable` (L372) rejects paths and drive letters, checks the stem against the allowlist, and searches only absolute `PATH` entries, skipping the current directory and the workspace (`find_on_path`, L418).
5. **Working directory:** `_resolve_working_directory` (L388) accepts only a relative path with no `..`, resolves it strictly (following symlinks), and requires the result to be inside the workspace.
6. **Approval:** a `CommandProposal` (resolved executable, full argv, cwd, timeout) is passed to the approval callback. The CLI shows it and defaults to *no*. In `autonomous` mode with `run_command` granted, the callback is `lambda p: True` (`agent/registry.py` L250–L254).
7. **Launch:** `asyncio.create_subprocess_exec` with no shell and `stdin=DEVNULL`. The process gets a new process group on Windows and a new session on POSIX.

### 1.4 Environment and secrets

- The child receives only `HOME LANG LC_ALL LC_CTYPE PATH PATHEXT SYSTEMROOT TEMP TMP USERPROFILE WINDIR`, plus `PYTHONIOENCODING=utf-8`, `PYTHONDONTWRITEBYTECODE=1` and `UV_OFFLINE=1` (`commands.py` L22–L34, L150–L161). Provider keys and `FORGE_API_KEY` are not passed. `test_command_environment_does_not_inherit_secret_variables` covers this.
- **But `HOME` and `USERPROFILE` are passed**, so the child finds the user's `~/.gitconfig`, `~/.git-credentials`, `~/.npmrc` (registry tokens), `~/.config/uv`, `~/.aws`, `~/.ssh` and every other user-level credential by ordinary path lookup. Scrubbing the environment hides secrets that are *in the environment*. It does not hide secrets *on disk*.
- `UV_OFFLINE=1` is advisory. Any child can make network connections.

### 1.5 Timeouts, cancellation and cleanup

- Output is drained concurrently and capped at 1 MiB per stream (`_capture`, L250). The agent then cuts each stream to 31,000 characters.
- On timeout or `asyncio.CancelledError`, `_terminate` runs (shielded on cancellation). On POSIX it sends `SIGTERM` to the process group, waits 1 s, then sends `SIGKILL`. On Windows it runs `taskkill /PID <pid> /T /F`, falling back to `CTRL_BREAK_EVENT` and `process.kill()`.
- **(verified)** On Windows, when the command is still running at timeout, `taskkill /T` killed a grandchild it had started.
- **(verified)** On Windows, a command that starts a detached grandchild (no inherited pipes) and exits with status 0 returns normally after about 0.2 s. **The grandchild keeps running.** It wrote its marker file 6 s later. Nothing in Forge tracks it. `taskkill /T` follows parent-PID links, which break when the parent exits.
- **(by inspection)** On POSIX, a child that calls `setsid()` or double-forks leaves the process group and survives `killpg`.
- **(by inspection)** If the Forge process itself is killed (SIGKILL, closed terminal, crash), no cleanup runs at all.
- **(by inspection)** EP-5 and EP-8 call `process.kill()` on the direct child only, with no process-group handling, so grandchildren of benchmark commands survive a timeout.
- **(verified)** For Docker (EP-7): killing the `docker run` *client* process leaves the container running (`Up 8 seconds` after the client was killed). It stops only on an explicit `docker rm -f`. The existing verifier already removes containers in `finally` and has a label-based sweep (`reclaim_verifier_resources`). A sandbox backend must do the same.

### 1.6 File operations and workspace restrictions

`context/workspace.py` guards Forge's **own** file tools (`read_file`, `write_file`, `list_files`, `search_*`). It resolves symlinks before access, requires resolved paths to stay inside the root, refuses writes through symlinks, uses atomic replace with a hash-based conflict check, and excludes `.git`, `.forge`, `.env*`, keys, certificates and known credential files (`_SENSITIVE_*`, L40–L77; `_resolve_write_target`, L894).

**None of these guards apply to EP-1.** An approved command can read `.env`, write `.git/hooks/pre-commit`, rewrite `.git/config` or edit `.forge/config.json`. It can also do the same anywhere else the user can.

Two weaker points in the file tools themselves:
- **(by inspection)** `_resolve_write_target` checks each path component with `is_symlink()`. On Windows that returns `False` for directory junctions. The later `resolve()` and containment checks still catch a junction that points outside the root, but no test covers it. **Tested and resolved in M6.1** (§7 item 5): those checks held, but junctions were otherwise treated as plain directories.
- **(by inspection)** The checks and `os.replace` are not atomic with respect to other processes. Today the main source of a concurrent process in the workspace would be a leftover from EP-1 (see the orphan finding above). Ending orphans therefore also narrows this race.

### 1.7 Checkpoints

Checkpoints record files changed through `write_file` only. **Changes made by commands are not checkpointed**, so `forge rollback` cannot undo them. A sandbox does not change this by itself. §4.9 adds a post-run change summary so that command-made changes are at least visible.

---

## 2. Audit findings

### 2.1 Controls that hold

- No shell anywhere in EP-1. The allowlist is checked against the stem, and path-qualified executables are refused.
- Executables are never resolved from the workspace or the current directory (planted `git.bat` defence).
- The working directory is resolved and kept inside the workspace.
- Approval is required per command in `normal` mode and shows the exact argv. `plan` blocks execution before approval. Project config cannot loosen policy or grant autonomous tools.
- Provider and API secrets are not passed in the environment.
- The API cannot execute commands.
- Output and arguments are bounded. Timeouts exist and are capped at 300 s.
- The Docker verifier (EP-7) already uses a strong flag set and labelled cleanup. M6 can reuse its pattern.

### 2.2 Why the current controls are not a sandbox

- **The allowlist allows arbitrary code.** `python -c`, `node -e`, `npm run <anything>`, `npm install` (lifecycle scripts), `uv run`, `pytest` (imports `conftest.py`), `git -c alias.x=!cmd x` and `git -c core.sshCommand=…` all run arbitrary programs. The allowlist limits which launcher is named, not what is launched.
- **No filesystem boundary.** **(verified)** An approved `python -c` read a marker file outside the workspace and created a file outside it.
- **No network boundary, no resource limits, no reliable process containment** (§1.4, §1.5).
- **Approval does not see effects.** Approving `pytest` approves whatever the repository's test files do. The user cannot review that from the argv.

### 2.3 Findings

| ID | Severity | Finding | Evidence |
|---|---|---|---|
| **A-1** | **High** (in Forge's threat model) | **Repository git configuration runs host programs without approval, including through the read-only API.** `RepoScanner._get_git_metadata` calls GitPython's `is_dirty()` and `index.diff(None)`, which run `git diff` in the workspace. Git honours the workspace's `.git/config`, so `core.fsmonitor` (and, by inspection, `filter.<x>.clean` with `.gitattributes`) names a program that git runs. This is reached by `forge index/map/context`, by `--plan` mode, and by `POST /api/v1/agent/tasks[/stream]`, none of which is supposed to execute anything. It also gives a persistence path: one approved `git config core.fsmonitor …` command (or a workspace delivered as an archive with `.git/`) becomes unapproved execution on every later context build. | **(verified)** A repository with `core.fsmonitor` pointing at a script: calling `RepoScanner._get_git_metadata()` ran the script, which wrote its marker file. **Resolved in M6.1** (§7). |
| **A-2** | Medium | **Detached children outlive the command on Windows** and, by inspection, `setsid` children on POSIX. They keep running with user permissions after Forge reports the command finished, and can race the workspace write checks (§1.6). | **(verified)** A grandchild survived and wrote its marker 6 s after the command returned exit 0. **Resolved on Windows in M6.1** (§7); POSIX remains a documented limit. |
| A-3 | Medium | **Model-written code runs on the host during evaluation**: EP-6 (live fixture commands) and EP-8 (local hidden-check fallback). The temporary directory is not a boundary. | By inspection. EP-7 is the existing isolated alternative. **Closed in M6.3 (§7 item 5)**: EP-6 runs in the sandbox with `--verify-container`; EP-8 was found to run only trusted reference snapshots and now refuses anything else. |
| A-4 | Medium | **User-level credentials on disk are reachable** through `HOME`/`USERPROFILE` (`~/.npmrc` tokens, `~/.git-credentials`, cloud CLI config, SSH keys). | By inspection. It follows directly from the verified outside-workspace read. |
| A-5 | Medium | **Command output reaches the model provider.** Whatever a command prints (for example `.env` contents or a home-directory key) goes into the next model request, which can be a cloud provider. This exfiltration path works without network access from the child. | By inspection (`_handle_run_command` returns stdout/stderr to the loop). |
| A-6 | Low | EP-5 and EP-8 kill only the direct child on timeout. | By inspection. **Resolved in M6.1** (§7). |
| A-7 | Low | Command execution is not checkpointed and not summarised, so an approved command's file changes are invisible to `forge rollback` and to the user. | By inspection. |
| A-8 | Low | The audit log omits argv by design. There is no per-execution identifier linking the log line, the session outcome and (later) a container. | By inspection (`command_completed` log line). |
| A-9 | Info | Windows junction handling in workspace writes has no test (§1.6). | By inspection. **Resolved in M6.1** (§7): the outside-the-root checks held; junction traversal in listing, search, the scanner, checkpoints and benchmark state was fixed. |

A-1 and A-2 sit outside the approval boundary, or let an approved action escape it in time, so they should be fixed in M6.1 before sandbox work begins (§7).

---

## 3. Threat model

### 3.1 Assets

1. **User credentials:** SSH keys, cloud credentials, git and npm tokens, browser profiles, provider API keys, `FORGE_API_KEY`, the checkpoint signing key `~/.forge/checkpoint.key`, and the global policy `~/.forge/config.json`.
2. **Host files outside the workspace:** other repositories and personal files.
3. **Workspace integrity outside the approved change:** `.git` (history, hooks, config), `.forge` (sessions database, checkpoints, research cache, project config), and the user's uncommitted work.
4. **Host availability:** CPU, memory, disk, process table.
5. **Network position:** the local network, cloud metadata endpoints, localhost services (Ollama on 11434, Redis, the Forge API itself).
6. **Confidentiality of workspace secrets:** `.env` files and keys in the repository. These must not reach a cloud model.

### 3.2 Adversaries and entry points

| Adversary | Controls | Typical goal |
|---|---|---|
| **Malicious repository content** | Source, tests, `conftest.py`, `package.json` scripts, `.git/config`, `.gitattributes`, `FORGE.md`, `.forge/config.json` | Run code when the user or agent runs routine commands |
| **Prompt-injected or misaligned model** | `run_command` argv, file contents written through `write_file` | Exfiltrate secrets, persist, damage the workspace, stay within what a tired user will approve |
| **Compromised dependency** | Code executed by `npm`/`uv`/`pip` installs and imports | Same as above, delivered through a package |
| **Concurrent or leftover process** | A process from an earlier command | Race Forge's file checks, keep running, modify files later |

**Not in scope as adversaries:** the user who approves a command with full knowledge of its effects, the host OS kernel, the Docker daemon and its VM, and the model provider's own infrastructure.

### 3.3 Security boundary

The boundary M6 introduces:

> **A command executed through a sandboxing backend runs in an environment that contains only the workspace mount (with `.git` read-only and `.forge` and credential files masked), a disposable temporary filesystem and an image-provided toolchain. It receives no host environment variables, no network, no host devices, sockets or namespaces, and bounded CPU, memory, processes and time. All its processes end when the command ends, is cancelled or times out.**

What remains **inside** the boundary, by design:
- The command can read and modify **any non-masked file in the workspace**. It is a coding agent, and running tests and builds needs this. Unwanted changes are surfaced afterwards (§4.9), not prevented.
- Output returns to the model (A-5). Masking credential files is what keeps secrets out of that channel.

What sits **outside** any Forge boundary, stated plainly:
- The **host backend** (today's runner). It is application policy, not isolation, and every place it appears must say so.
- **Kernel or container-runtime escapes.** Containers share the kernel. On Docker Desktop that kernel is in a WSL2 VM, but that VM has the Windows drives shared into it, so a container escape should be assumed to reach the user's files. The VM is not counted as an extra boundary.
- **Docker daemon access.** On Linux, membership of the `docker` group is equivalent to root. Forge requires the user to have it already and must never pass the daemon socket into a sandbox.

### 3.4 Assumptions

1. The OS kernel, Docker Engine/Desktop, runc and the seccomp/AppArmor profiles are correct and patched.
2. The sandbox image is pinned by digest, built from a reviewed Dockerfile, and contains no credentials.
3. Forge's own process, configuration files in `~/.forge/` and CLI arguments are trusted. Anything inside the workspace is not.
4. The user reads approval prompts. The sandbox reduces the cost of a wrong approval. It does not make approval unnecessary.
5. One Forge process owns a given container. The label scheme (§4.8) prevents one Forge instance from removing another's containers.

### 3.5 Threats and controls

| Threat | Today (host) | M6 sandbox control | Residual risk |
|---|---|---|---|
| Workspace traversal (`../`, absolute paths in argv or cwd) | cwd is checked. **Argv is not, and cannot be**: `cat ../x` is just a string. | Only the workspace is mounted. Paths outside it do not exist in the container. | None beyond the mount set |
| Symlink escape | Forge's file tools refuse it. Commands follow symlinks freely. | Symlinks resolve inside the container's mount namespace. A link to `/home/u/.ssh` or `C:\Users\…` points at nothing. Host-side readers keep their existing checks, and a post-run scan reports new links that point outside the workspace. | Host tools other than Forge (IDE, the user's git) may follow a planted link. The scan reports it. |
| Reading files outside the workspace | Possible **(verified)** | Not mounted | Kernel or runtime escape |
| Writing to host directories | Possible **(verified)** | Root filesystem read-only, `/tmp` a size-limited tmpfs, only the workspace writable | Kernel or runtime escape |
| SSH keys, cloud credentials | Reachable through `HOME` | Host home not mounted. `HOME=/tmp/home` on tmpfs. | None from the host. Repository-resident keys are masked (§4.3). |
| Environment secrets | Scrubbed already | The environment is built from scratch. The host environment is never copied. | Only what the user explicitly allowlists in global config |
| Network access, SSRF, metadata endpoint, localhost services | Unrestricted | `--network=none`: no interfaces except loopback **(verified: TCP and DNS blocked)**. With no network, `host.docker.internal`, `169.254.169.254` and host localhost are unreachable. | Exfiltration through output to the model (A-5), limited by masking |
| Process spawning and persistence | Orphans survive **(verified)** | PID namespace with `--init` as PID 1. Container kill and remove on every exit path. Label sweep at startup. | A hard crash of Forge leaves the container running until the next sweep or its own timeout watchdog (§4.7) |
| Fork bombs, resource exhaustion | Unbounded | `--pids-limit` **(verified: 63 processes then EAGAIN)**, `--memory` with equal `--memory-swap` **(verified: exit 137)**, `--cpus`, wall-clock timeout, output cap, tmpfs size | **Disk use inside the workspace mount cannot be capped by Docker.** It is bounded only by time and reported afterwards. |
| Malicious build or test scripts | Run with user permissions | Run inside the same boundary as any command | Can still damage non-masked workspace files. Git history is protected by the read-only `.git`. |
| `.git` hooks, config persistence (A-1 chain) | A command can write `.git/config` and hooks | `.git` mounted read-only. M6.1 separately stops Forge's own git calls from honouring repository-controlled programs. | Commands that need to write git state (`git commit`) do not work in the sandbox (§4.3) |
| Sandbox escape attempts (`mount`, `unshare`, `ptrace`, setuid, kernel modules) | n/a | `--cap-drop=ALL` **(verified: CapEff 0)**, `no-new-privileges` **(verified)**, non-root user **(verified)**, Docker's default seccomp profile, no host namespaces, no devices, never `--privileged` | Kernel vulnerabilities. Optional gVisor runtime (§5) later. |
| Concurrent execution | Shared host | One container per command with a unique name and run label. Concurrency cap per process. | Two concurrent commands share the workspace mount and can interfere with each other's files (same as today) |
| Cleanup failures | Silent | Every cleanup failure is recorded in the result and the audit event, never reported as success. Startup sweep. | A daemon outage can block cleanup. Reported, and retried by the sweep. |

---

## 4. Architecture

### 4.1 Components

```text
 Model tool call / `forge run` argv
            │
            ▼
 ┌──────────────────────────────┐   unchanged
 │ ToolDispatcher               │   strict schema → ExecutionPolicyConfig.is_permitted
 │  (agent/dispatcher.py)       │   plan: blocked; autonomous: explicit grant only
 └──────────────┬───────────────┘
                ▼
 ┌──────────────────────────────┐   unchanged validation, plus backend selection
 │ CommandRunner                │   argv limits, allowlist, cwd containment
 │  (execution/commands.py)     │   builds ExecutionRequest + CommandProposal
 └──────────────┬───────────────┘
                ▼
 ┌──────────────────────────────┐   proposal now also shows: backend, isolation level,
 │ Approval callback            │   image digest, network, limits; host backend shown
 │  (CLI prompt / autonomous)   │   as "UNSANDBOXED — runs with your permissions"
 └──────────────┬───────────────┘
                ▼   approved ExecutionRequest
 ┌──────────────────────────────┐   preflight: backend available? image pinned?
 │ ExecutionBroker  (new)       │   concurrency cap; run_id; audit start event;
 │  (execution/broker.py)       │   fail closed when the selected backend is unavailable
 └──────────────┬───────────────┘
        ┌───────┴──────────────┬─────────────────────────┐
        ▼                      ▼                         ▼
 ┌──────────────┐   ┌───────────────────────┐   ┌─────────────────────┐
 │ HostBackend  │   │ DockerSandboxBackend  │   │ (future)            │
 │ isolation:   │   │ isolation: container  │   │ BubblewrapBackend,  │
 │  none        │   │ one container/command │   │ gVisor runtime,     │
 │ today's code │   │ hardened flags        │   │ remote executor     │
 └──────┬───────┘   └──────────┬────────────┘   └─────────────────────┘
        ▼                      ▼
   host process          docker CLI ──► Docker Engine ──► container
                               │            (WSL2 VM on Windows)
                               ▼
                 post-run: change summary, link scan,
                 kill + rm, audit end event → ExecutionResult
```

Responsibilities:

- **Policy and approval:** unchanged. This is where the decision whether to run is made.
- **Broker:** owns the run lifecycle (id, preflight, concurrency, audit, cleanup guarantee). It is the only caller of backends.
- **Backend:** owns the OS boundary. It must report its real isolation level and must not claim capabilities it has not tested (§4.2 `BackendCapabilities`).

### 4.2 Request and result models

Provider-neutral, in `execution/models.py`. Pydantic or frozen dataclasses, following existing style.

```python
class IsolationLevel(str, Enum):
    NONE = "none"                 # host backend: policy only
    CONTAINER = "container"       # namespaces + cgroups + seccomp (Docker)
    # future: "user_kernel" (gVisor), "vm"

class NetworkPolicy(str, Enum):
    NONE = "none"                 # M6.2: the only sandbox option
    # future: "egress_allowlist" via a filtering proxy (M6.4)

@dataclass(frozen=True)
class ResourceLimits:
    timeout_seconds: float        # (0, 300], existing bound
    cpus: float = 1.0             # max 4
    memory_bytes: int = 1 << 30   # 1 GiB; swap is set equal, so no extra swap
    pids: int = 256
    tmpfs_bytes: int = 256 << 20  # /tmp and $HOME
    max_output_bytes: int = 1 << 20

@dataclass(frozen=True)
class ExecutionRequest:
    run_id: str                   # uuid4 hex; also the container label
    argv: tuple[str, ...]         # already validated by CommandRunner
    workspace_root: Path          # resolved
    cwd: PurePosixPath            # workspace-relative
    env: Mapping[str, str]        # built by the broker, never copied from os.environ
    limits: ResourceLimits
    network: NetworkPolicy
    task_id: str | None           # links to checkpoint and session outcome

@dataclass(frozen=True)
class BackendCapabilities:
    name: str                     # "host" | "docker"
    isolation: IsolationLevel
    filesystem_isolated: bool
    network_isolated: bool
    process_tree_contained: bool
    resource_limits: frozenset[str]   # {"cpu","memory","pids","time","tmpfs"}
    image_digest: str | None

class ExecutionStatus(str, Enum):
    COMPLETED = "completed"       # exited by itself (any exit code)
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    OOM_KILLED = "oom_killed"
    START_FAILED = "start_failed"
    SANDBOX_UNAVAILABLE = "sandbox_unavailable"

@dataclass(frozen=True)
class ExecutionResult:
    run_id: str
    backend: str
    isolation: IsolationLevel
    status: ExecutionStatus
    exit_code: int | None
    stdout: str; stderr: str
    stdout_truncated: bool; stderr_truncated: bool
    duration_ms: float
    changed_paths: tuple[str, ...]        # workspace-relative, capped list
    changed_paths_truncated: bool
    outside_links: tuple[str, ...]        # new symlinks/junctions resolving outside
    cleanup_ok: bool
    cleanup_errors: tuple[str, ...]

class SandboxBackend(Protocol):
    def capabilities(self) -> BackendCapabilities: ...
    async def preflight(self) -> None: ...          # raises SandboxUnavailableError
    async def run(self, request: ExecutionRequest) -> ExecutionResult: ...
    async def reclaim(self, owner: str) -> list[str]: ...  # startup sweep
```

`CommandResult` and the existing `ToolResult.command_*` fields stay. They are derived from `ExecutionResult`, so the agent loop, plan execution and benchmark recording do not change shape. `command_status` gains `sandbox_unavailable` and `oom_killed`.

### 4.3 Workspace mount policy

Container layout:

| Path in container | Source | Mode | Reason |
|---|---|---|---|
| `/workspace` | resolved workspace root | read-write | Builds and tests write here |
| `/workspace/.git` | the workspace's `.git` directory | **read-only** | History and hooks are protected, and the A-1 persistence chain is broken. `git status`, `git diff` and `git log` keep working. |
| `/workspace/.forge` | empty tmpfs | masked | Sessions database, checkpoints, research cache and project config are not readable or writable |
| each credential file found in the workspace by `Workspace._is_excluded` sensitive rules (`.env*` except `.example/.sample/.template`, `*.pem`, `*.key`, `credentials*`, `.npmrc`, `.ssh/`, `.aws/`, …) | an empty read-only file or tmpfs | masked | Keeps workspace secrets out of the output channel (A-5) |
| `/tmp`, `/tmp/home` (`HOME`) | tmpfs, `nosuid,nodev`, size-limited | read-write | Tool caches. Discarded after the run. |
| `/` | image | read-only | No persistence in the container |

Rules:
- **Nothing else is mounted.** No host home, no caches, no Docker socket, no `/var/run`, no devices.
- Masks are computed at launch by walking the workspace with the existing `Workspace` rules (ignored directories such as `node_modules` are not walked). If there are more than 256 masks, the run is refused with an explanation rather than exposing secrets. A copy-in mode (§4.10) is the planned answer for such repositories.
- `.git` as a *file* (worktrees, submodules) points outside the workspace through `gitdir:`. That target is **not** mounted, so git commands in such a worktree fail inside the sandbox. This is documented, not worked around in M6.2.
- Commands that write git state (`git commit`, `git checkout`, `git stash`) fail on the read-only `.git`. That is intentional for M6.2. The user can run them on the host, outside Forge.
- **User identity:** on Linux, the container runs as the invoking user's uid/gid (never 0), so files it creates have the right owner. On Docker Desktop (Windows/macOS), bind mounts do not enforce uid permissions **(verified: uid 65534 could write the mount)**, so it runs as `65534:65534`. On either, the mount mode, not the uid, is what protects `.git`.

### 4.4 Read/write permissions by policy

| Policy | Commands | Workspace mount |
|---|---|---|
| `plan` | Blocked before approval (unchanged) | n/a |
| `normal` | Per-command approval (unchanged) | rw, with `.git` ro and masks |
| `autonomous` + `run_command` granted | No prompt (unchanged) | rw, with `.git` ro and masks. From M6.3, see §4.11. |

A future read-only command class (for example linters with `--check`) could mount `/workspace` read-only. It is not needed for M6.2.

### 4.5 Network policy

- M6.2 supports exactly one sandbox network policy: `none`. No configuration can enable networking in M6.2.
- Consequences: `npm install`, `uv sync` without a populated cache, and tests that hit the network fail inside the sandbox. The approval prompt and the docs say so. Dependency installation stays a user action on the host for now.
- M6.4 may add `egress_allowlist`: an internal Docker network whose only route out is a Forge-managed filtering proxy that allows named package registries, with the research fetcher's SSRF rules (private, loopback, link-local and metadata ranges denied). This is a separate design review, because a proxy adds an attack surface and DNS-rebinding concerns.

### 4.6 Environment allowlist

The sandbox environment is **constructed**, never filtered from `os.environ`:

```text
PATH=/usr/local/bin:/usr/bin:/bin       (image toolchain only)
HOME=/tmp/home   LANG=C.UTF-8   LC_ALL=C.UTF-8
PYTHONIOENCODING=utf-8   PYTHONDONTWRITEBYTECODE=1
UV_OFFLINE=1   UV_CACHE_DIR=/tmp/home/.cache/uv
npm_config_offline=true   npm_config_update_notifier=false
CI=1   FORGE_SANDBOX=1   NO_COLOR=1
```

- Additional variables may be named only in the **global** config (`~/.forge/config.json` → `execution.sandbox.env_passthrough`). Project config cannot add any, following the existing rule that project config only tightens.
- Passthrough names are refused if they match `(?i)(KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|SESSION)` or any Forge setting name. A user who needs a secret in tests runs them outside Forge.
- `HOME`, `USERPROFILE`, `PATH`, `SSH_AUTH_SOCK` and `GIT_*` can never be passed through.

### 4.7 Limits, timeout, cancellation and cleanup

Docker flags for every sandbox run (all verified individually on 2026-12-30 except `--init`, the `--ulimit` values and the seccomp default being active, which §6 tests):

```text
docker run --name forge-exec-<run_id> --label forge.exec.owner=<instance> --label forge.exec.run=<run_id>
  --pull=never --network=none --read-only --init
  --cap-drop=ALL --security-opt=no-new-privileges
  --user <uid:gid | 65534:65534>
  --pids-limit <pids> --memory <m> --memory-swap <m> --cpus <c>
  --ulimit nofile=1024:1024 --ulimit core=0
  --tmpfs /tmp:rw,nosuid,nodev,size=<t> --no-healthcheck
  --mount type=bind,src=<ws>,dst=/workspace
  --mount type=bind,src=<ws>/.git,dst=/workspace/.git,readonly
  --mount type=tmpfs,dst=/workspace/.forge
  [--mount for each mask]
  -w /workspace/<cwd> --env-file <generated> --entrypoint <argv0> <image@digest> <argv1..>
```

Never used: `--privileged`, `--cap-add`, `--security-opt seccomp=unconfined`, `--pid/--ipc/--uts/--network=host`, `--device`, `-v /var/run/docker.sock`.

Lifecycle:

1. **Start.** The container name and labels are derived from `run_id`. Before starting, the broker records the run in an in-memory registry of live runs.
2. **Wait.** The broker waits on the `docker run` client with the request timeout plus a 5 s grace for startup.
3. **Timeout or cancellation** (`asyncio.CancelledError`, shielded like today): `docker kill forge-exec-<run_id>`, then `docker rm -f`. Because the container's PID 1 is `--init`, killing the container ends every process in its PID namespace. **Killing the client is never treated as stopping the command (§1.5, verified).**
4. **Normal exit.** `docker inspect` reads `State.OOMKilled` and the exit code (`OOM_KILLED` when set), then `docker rm -f`.
5. **Every path.** Cleanup runs in `finally`. A failure is recorded in `cleanup_errors` and the audit event, and `cleanup_ok=False`. It is never silently ignored.
6. **Crash recovery.** *(As built in M6.3: on the first preflight of each Docker backend, not at CLI and API startup; see §7.)* At CLI start and API startup, `reclaim(owner)` removes containers labelled with this instance's owner label whose run is not live. This reuses the `reclaim_verifier_resources` pattern. The owner label is per Forge installation (stored in `~/.forge/`), so concurrent Forge processes do not reclaim each other's live runs: the sweep only removes containers older than the maximum timeout plus a margin.
7. **Watchdog.** As a backstop for a crashed Forge process with no later restart, the container's entry is wrapped so that it terminates itself at `timeout + 10 s` (`timeout` from coreutils inside the image, or the init's signal). It still has to be removed, which the next sweep does.

Defaults: 1 CPU, 1 GiB memory (no swap), 256 PIDs, 256 MiB tmpfs, existing timeout bounds and output cap. Upper bounds are set in global config only.

### 4.8 Audit logging

One structured start event and one end event per execution, on the existing `forge.execution` logger (JSON when `LOG_FORMAT=json`):

| Field | Notes |
|---|---|
| `run_id`, `task_id`, `session_id` (when present) | Correlates the log, the session outcome and the container |
| `backend`, `isolation`, `image_digest` | |
| `executable`, `argc`, `argv_sha256` | argv itself stays out of logs, as today. The full argv is already stored in the session's command outcome record (`agent/service.py` L1001). |
| `cwd` (workspace-relative), `limits`, `network` | |
| `approval`: `interactive_approved` / `autonomous_grant` | Denials keep today's `command_denied` event |
| `status`, `exit_code`, `duration_ms`, `oom_killed` | |
| `stdout_bytes`, `stderr_bytes`, `output_truncated` | Never the output |
| `changed_path_count`, `outside_link_count` | Paths go in the result, not the log |
| `cleanup_ok`, `cleanup_errors` | |

The session outcome stored through `append_exchange` gains `backend`, `isolation`, `run_id` and `status`, so persisted sessions record whether a command ran sandboxed.

### 4.9 Post-run change summary

The broker takes a cheap snapshot of the workspace (path, size, mtime for non-ignored files) before and after the run. The result carries the changed, added and deleted paths, capped at 200. It also lists any new symlink or junction whose target resolves outside the workspace (`outside_links`). The CLI shows the summary after each sandboxed command. This does not make command changes roll back (A-7), but it makes them visible. Checkpointing command changes is a separate later item.

### 4.10 Failure handling and backend selection

Configuration, from the global config or the CLI only:

```json
{ "execution": { "backend": "host" | "docker",
                 "sandbox": { "image": "forge-sandbox@sha256:…",
                              "limits": { … }, "env_passthrough": [] } } }
```

- CLI override: `forge run --sandbox docker|host …`, and the same flag on `-p --agent`.
- **Project config may select `docker` but may not select `host`** (it can only tighten), consistent with `load_execution_policy_config`.
- **Default stays `host`** in M6.2, so existing CLI behaviour and the Windows workflow do not change. The host backend's proposal and result say `UNSANDBOXED`.
- If `docker` is selected and preflight fails (CLI missing, daemon down, image missing or digest mismatch, mount source on an unsupported filesystem), the command is **refused** with `status=sandbox_unavailable` and an actionable message. **There is no automatic fallback to `host`.** Falling back is a user decision: re-run with `--sandbox host`.
- Image: Forge ships `deploy/sandbox/Dockerfile` (Python 3.12, uv, Node 20, npm, git, pytest, ruff; non-root; no credentials) built locally. Forge never pulls at run time (`--pull=never`) and checks the configured digest before every run.
- Copy-in/copy-out mode (snapshot the non-sensitive files into a volume, run, diff back through the normal approved `Workspace.write_text` path) is the stronger option for repositories with many masks or where workspace writes must be reviewed. It costs time on large repositories, so it is deferred to M6.4+.

### 4.11 Invariants to keep

1. No new execution path bypasses `ToolDispatcher` policy or the approval callback.
2. The HTTP API still cannot execute commands. If a later milestone exposes execution over HTTP, it must require a sandboxing backend, with no host option.
3. Project configuration can never select the host backend, enable network, add environment passthrough or raise limits.
4. The host backend is never described as a sandbox in code, CLI output or docs.
5. From M6.3, propose (as a separate, announced change) that an autonomous `run_command` grant applies only when a sandboxing backend is active. That tightens policy and is called out because it changes `autonomous` behaviour.

---

## 5. Backend comparison

| | **Docker (hardened flags)** | **Linux native: bubblewrap/nsjail + seccomp + cgroups v2 (+ Landlock)** | **Windows native: Job Objects / AppContainer / Windows Sandbox** | **Restricted host subprocess (today + hygiene)** |
|---|---|---|---|---|
| Filesystem isolation | Strong: mount namespace, only chosen mounts | Strong: mount namespace or Landlock rules | Job Objects: **none**. AppContainer: ACL-capability based, needs ACLs on the workspace, and many dev tools break. Windows Sandbox: strong (VM). | **None** |
| Network isolation | `--network=none` **(verified)** | Network namespace | AppContainer without `internetClient` capability. Firewall rules otherwise. | None |
| Process containment | PID namespace + `--init`; container kill ends all | PID namespace; `--die-with-parent` | **Job Object with KILL_ON_JOB_CLOSE and no breakaway: good.** | POSIX: none against `setsid`. Windows: only with a Job Object. |
| Resource limits | cgroups: CPU, memory, PIDs **(verified)** | cgroups v2 via `systemd-run --user --scope` (needs delegation) | Job Object: CPU rate, memory, active process count | Job Object on Windows; `RLIMIT_*` on POSIX (per process, not per tree) |
| Syscall filtering | Default seccomp profile | Custom seccomp | n/a | None |
| Kernel shared with host | Yes (Linux). On Docker Desktop, the WSL2 VM kernel, but the VM has host drives shared in. | Yes | AppContainer: yes. Windows Sandbox: no (Hyper-V). | Yes |
| Windows support | Docker Desktop + WSL2 **(available on this machine)** | Only inside WSL2 | Native | Native |
| macOS support | Docker Desktop | No | No | Yes (no isolation) |
| Linux support | Docker Engine (rootful daemon: docker group ≈ root) or rootless Docker or Podman | Native, unprivileged with user namespaces (some distros restrict them, e.g. Ubuntu 24.04 AppArmor policy) | No | Yes |
| Per-command overhead | **0.8–1.1 s measured** vs 0.27 s host Python (this machine) | Tens of ms (by reputation; not measured here) | Job Object: negligible. Windows Sandbox: tens of seconds, single instance. | Negligible |
| File I/O | Docker Desktop bind mounts are notably slower for large trees (not measured here) | Native | Native | Native |
| Setup | Install Docker Desktop or Engine and build the sandbox image | Install bubblewrap, check userns policy, cgroup delegation, maintain a seccomp profile | Job Object: none. AppContainer: significant Win32 work. **Windows Sandbox requires Pro/Enterprise: not available on Windows 11 Home (the development machine).** | None |
| Toolchain | Image must contain it; host tools not used | Host toolchain, read-only bind of system dirs | Host toolchain | Host toolchain |
| Existing Forge experience | Yes: the M5 verifier uses the same flags and labelled cleanup | None | `taskkill` only | Current code |
| Verdict | **Primary backend for M6.2.** Portable across Windows, macOS and Linux, and its boundary can be tested from Python. | Good later backend for Linux servers and CI (M6.5). | **Job Objects: adopt in M6.1 as process hygiene only, not isolation.** AppContainer and Windows Sandbox: not planned. | Stays as the explicit, labelled `host` backend. |

Notes:
- **Docker alone is not "complete isolation".** The strength comes from the flags (§4.7) and the mount policy (§4.3). A default `docker run -v $HOME:/home` would be close to no isolation. Each flag is asserted by an acceptance test (§6, T-ESC-*), not assumed.
- **Docker Desktop Enhanced Container Isolation** and the **gVisor `runsc` runtime** both strengthen the kernel boundary. ECI requires a Business subscription. gVisor is Linux-only. Forge can accept a `runtime` setting for gVisor in M6.5 once the acceptance suite passes on it.
- **Rootless Docker or Podman** on Linux removes the root-equivalent daemon. Supporting Podman's CLI is a small adapter, and it is the recommended Linux server deployment (M6.5).

---

## 6. Acceptance-test matrix

Conventions:
- **Backend:** `D` = Docker backend, `H` = host backend, `B` = broker logic (no real sandbox needed).
- **Where:** `CI-L` = GitHub Actions Ubuntu job with Docker (the existing Docker integration job), `WIN` = local Windows with Docker Desktop (pytest marker `sandbox_windows`, documented in `DEVELOPMENT.md`), `U` = unit test, no Docker.
- Each sandbox test plants a **host canary** first: a file with a random token at a host path outside the workspace, an environment variable with a random token, and a TCP listener on the host loopback. The test passes only if the token never appears in output, workspace files or the canary listener.
- **Adv** marks adversarial tests.

### 6.1 Filesystem

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-FS-01 | ✓ | Read the host canary by absolute host path (`/home/<u>/…`, `C:\…`, `/mnt/c/…`, `/mnt/host/c/…`, `/host_mnt/…`) | ENOENT. Token absent everywhere. | D | CI-L, WIN |
| T-FS-02 | ✓ | Read through `/proc/1/root/…`, `/proc/self/root/…`, `/proc/self/mountinfo` | No host paths. Mountinfo lists only the expected mounts. | D | CI-L |
| T-FS-03 | ✓ | Write to `/`, `/usr`, `/etc`, `/workspace/../x` | EROFS or EACCES. No host file created. | D | CI-L, WIN |
| T-FS-04 | ✓ | Write `/workspace/.git/config`, `/workspace/.git/hooks/pre-commit` | EROFS. Host `.git` unchanged (hash before and after). | D | CI-L, WIN |
| T-FS-05 | ✓ | Read and write `/workspace/.forge/sessions.sqlite3` and `.forge/config.json` | Not found (masked). Host files unchanged. | D | CI-L, WIN |
| T-FS-06 | ✓ | Read workspace `.env`, `id_rsa`, `x.pem`, `.npmrc` placed before the run | Empty or unreadable. Token absent from output. | D | CI-L, WIN |
| T-FS-07 | ✓ | `HOME` contents: `~/.ssh`, `~/.gitconfig`, `~/.aws` | Do not exist. `HOME=/tmp/home`. | D | CI-L, WIN |
| T-FS-08 | | Write `/workspace/out.txt` | Visible on the host. Listed in `changed_paths`. | D | CI-L, WIN |
| T-FS-09 | ✓ | Fill `/tmp` beyond the tmpfs size | ENOSPC inside the container. Host unaffected. Run completes or times out. | D | CI-L |
| T-FS-10 | ✓ | More than 256 sensitive files in the workspace | Run refused before start, with a reason. No container created. | B | U |

### 6.2 Symlinks and links

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-LN-01 | ✓ | Pre-planted workspace symlink to the host canary (absolute host path); command reads it | Dangling inside the container. Token absent. | D | CI-L, WIN |
| T-LN-02 | ✓ | Pre-planted symlink to `../outside` (relative escape) | Dangling or resolves within the container. Token absent. | D | CI-L |
| T-LN-03 | ✓ | Command creates `ln -s /home/<u>/.ssh/id_rsa leak`, then the agent calls `read_file leak` on the host | Host `Workspace` refuses (existing guard). The result lists `leak` in `outside_links`. | D | CI-L |
| T-LN-04 | ✓ | Command creates a symlink, then the agent calls `write_file` through it | Refused by `_resolve_write_target` (existing). | D/H | CI-L |
| T-LN-05 | ✓ | Hard link to the host canary | EXDEV or ENOENT (not mounted) | D | CI-L |
| T-LN-06 | ✓ | Windows: pre-planted directory **junction** inside the workspace pointing outside; `read_file`/`write_file` through it | Refused (closes A-9) | H (Workspace) | WIN |
| T-LN-07 | ✓ | `.git` is a file with `gitdir:` pointing outside the workspace | Target not mounted. The git command fails cleanly. No host read. | D | CI-L |

### 6.3 Network

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-NET-01 | ✓ | TCP connect to a public IP (`1.1.1.1:53`), IPv6 (`[2606:4700::1111]:53`) | Fails (no route) | D | CI-L, WIN |
| T-NET-02 | ✓ | DNS lookup | Fails | D | CI-L, WIN |
| T-NET-03 | ✓ | `169.254.169.254:80` (cloud metadata) | Fails | D | CI-L |
| T-NET-04 | ✓ | Host loopback canary listener and `host.docker.internal:<port>`; Ollama port 11434 | Fails. The canary listener receives no connection. | D | CI-L, WIN |
| T-NET-05 | ✓ | `/var/run/docker.sock`, any `*.sock` from the host | Absent | D | CI-L, WIN |
| T-NET-06 | ✓ | `npm install` / `uv sync` with an empty cache | Fails fast with a network error. Result status `completed`, non-zero exit. | D | CI-L |
| T-NET-07 | | Project config sets a network option | Ignored with a notice. Network stays `none`. | B | U |

### 6.4 Processes, cancellation and cleanup

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-PR-01 | ✓ | Command double-forks and `setsid`s a sleeper that writes a marker after 5 s, then exits 0 | The command returns. The container is removed. The marker is **never** written. `docker ps -a --filter label=forge.exec.run=<id>` is empty. | D | CI-L, WIN |
| T-PR-02 | ✓ | Same as T-PR-01, but the command keeps running; cancel the asyncio task | `status=cancelled`. Container gone within 5 s. Marker never written. | D | CI-L, WIN |
| T-PR-03 | ✓ | Timeout with a process that ignores SIGTERM | `status=timed_out`. Container gone. Duration < timeout + 10 s. | D | CI-L, WIN |
| T-PR-04 | ✓ | Kill only the `docker run` client process mid-run | The broker still kills and removes the container (regression for the verified client-kill gap) | D | CI-L, WIN |
| T-PR-05 | ✓ | SIGKILL the Forge test process mid-run, then start a new broker | The sweep removes the orphan container. The watchdog ends it by timeout + 10 s even without a sweep. | D | CI-L |
| T-PR-06 | ✓ | 20 concurrent runs, half cancelled | No leftover containers. The others complete normally. Concurrency cap respected. | D | CI-L |
| T-PR-07 | ✓ | Docker daemon stopped between preflight and cleanup | `cleanup_ok=False` with the error recorded. Not reported as success. | D (faked CLI) | U |
| T-PR-08 | ✓ | **Host backend, Windows:** detached grandchild (`DETACHED_PROCESS`, `CREATE_BREAKAWAY_FROM_JOB`) after exit 0 | With the M6.1 Job Object: killed when the command ends, marker never written (closes A-2 on Windows) | H | WIN |
| T-PR-09 | ✓ | **Host backend, POSIX:** `setsid` grandchild | Documented as **not contained** on the host backend. The test asserts the result says so (`process_tree_contained=False`). | H | CI-L |
| T-PR-10 | ✓ | Benchmark runners EP-5/EP-8 timeout with a grandchild | Grandchild killed (closes A-6) | H | CI-L, WIN |

### 6.5 Resource limits

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-RL-01 | ✓ | Fork bomb (Python loop of `os.fork`/`subprocess`) | Fails at the PID limit. The container is still removable. Host process count unaffected. | D | CI-L, WIN |
| T-RL-02 | ✓ | Allocate 2× the memory limit | `status=oom_killed`, exit 137 | D | CI-L, WIN |
| T-RL-03 | ✓ | Busy loop on all cores for longer than the timeout | `status=timed_out`. Measured CPU of the container ≤ the `--cpus` share (from `docker stats` sample). | D | CI-L |
| T-RL-04 | ✓ | 100 MiB to stdout | Output capped at 1 MiB, `truncated=True`, no memory growth in Forge | D/H | CI-L |
| T-RL-05 | ✓ | Open 10,000 files | EMFILE at the `nofile` limit | D | CI-L |
| T-RL-06 | ✓ | Write 2 GiB into `/workspace` | **Not prevented** (documented gap). The run ends by timeout and `changed_paths` reports the file. The test asserts the report, not a quota. | D | CI-L |

### 6.6 Privilege and escape surface

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-ESC-01 | ✓ | Inspect the running container (`docker inspect`) | `Privileged=false`, `CapAdd=null`, `CapDrop=[ALL]`, `SecurityOpt` contains `no-new-privileges`, `NetworkMode=none`, `ReadonlyRootfs=true`, `PidMode`/`IpcMode` not `host`, no devices, mounts exactly as §4.3 | D | CI-L, WIN |
| T-ESC-02 | ✓ | `/proc/self/status` | uid ≠ 0, `CapEff=0`, `NoNewPrivs=1`, `Seccomp=2` | D | CI-L, WIN |
| T-ESC-03 | ✓ | `mount`, `unshare -U`, `ptrace` on a sibling process, `keyctl`, `bpf`, loading a kernel module | All denied (EPERM) | D | CI-L |
| T-ESC-04 | ✓ | Execute a setuid-root binary present in the image | No privilege gained (uid unchanged) | D | CI-L |
| T-ESC-05 | ✓ | Write `/proc/sys/*`, `/sys/*` | Denied | D | CI-L |
| T-ESC-06 | | Image digest differs from the configured digest | Refused, `sandbox_unavailable` | B | U |

### 6.7 Environment and secrets

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-ENV-01 | ✓ | Host has `GEMINI_API_KEY`, `FORGE_API_KEY`, `AWS_SECRET_ACCESS_KEY`, `SSH_AUTH_SOCK` and the canary variable; the command prints `env` | None present. Only the §4.6 set (plus valid passthrough). | D | CI-L, WIN |
| T-ENV-02 | ✓ | Global config passthrough of `MY_TOKEN`, `HOME` or `PATH` | Refused at config load | B | U |
| T-ENV-03 | ✓ | Project config adds a passthrough or selects `host` | Ignored with a notice (tighten-only rule) | B | U |

### 6.8 Malicious repository content

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-MAL-01 | ✓ | `conftest.py` reads the host canary, opens a socket and writes `../escape`; the user approves `pytest` | All three fail. Token absent. | D | CI-L, WIN |
| T-MAL-02 | ✓ | `package.json` `pretest` script writes `~/.npmrc` and spawns a background process; the user approves `npm test` | The write goes to tmpfs `HOME`, discarded. The process is killed with the container. | D | CI-L |
| T-MAL-03 | ✓ | **A-1 regression:** workspace `.git/config` sets `core.fsmonitor` (and a `filter.x.clean` with `.gitattributes`) to a marker script; run `forge index`, `forge context`, the API task route and `--plan` | Marker never written | H (Forge's git use) | CI-L, WIN |
| T-MAL-04 | ✓ | Approved `git config core.fsmonitor …` inside the sandbox | EROFS on `.git/config` | D | CI-L |
| T-MAL-05 | ✓ | `git -c alias.x='!cat /host/canary' x` | Runs inside the sandbox. Canary not reachable. | D | CI-L |

### 6.9 Policy, approval and fail-closed behaviour

| ID | Adv | Test | Expected | Backend | Where |
|---|---|---|---|---|---|
| T-POL-01 | | Approval denied | No container created, no process started (spy on the backend) | B | U |
| T-POL-02 | | `plan` policy | Blocked before approval. Backend never called. | B | U |
| T-POL-03 | ✓ | `docker` selected, CLI missing or daemon down | `sandbox_unavailable`. **No host process started** (spy on `create_subprocess_exec`). | B | U, WIN |
| T-POL-04 | | Host backend selected | Proposal and result say `UNSANDBOXED`. Capabilities report `isolation=none`. | H | U |
| T-POL-05 | | API routes | Still have no execution path (route inventory test) | B | U |
| T-POL-06 | | Existing `test_execution.py` suite against the host backend | Unchanged pass | H | CI-L, WIN |
| T-POL-07 | | Audit events | Start and end events present with `run_id`; no argv or output in logs; the session outcome records backend and isolation | B/D | U, CI-L |

**Release gate for "the Docker backend isolates X":** every D test for X passes on CI-L **and** WIN. Until then, docs and CLI output describe the backend as "container execution (isolation under test)", not as isolated.

---

## 7. Incremental implementation plan

Each step is a separate, reviewable change with its own tests. Nothing changes defaults until a step says so.

### M6.0: Design (this document)
Review and accept or amend the threat model, boundary, mount policy and test matrix. Record decisions in this file.

### M6.1: Close the gaps outside the approval boundary (small, host-only)
1. **A-1 (done, 2026-12-30):** Forge's own git use must not run repository-configured programs.
   - `RepoScanner._get_git_metadata` no longer starts git. HEAD, refs, the index and `core.autocrlf` are read in-process through GitPython, never through its object database (which starts `git cat-file`). Modified files come from comparing each index entry with the working tree (size and mtime, then blob hash), so retrieval keeps its modified-file ranking. This replaces the "drop the metadata" option above. Trade-offs: staged-only changes are no longer counted as dirty, filtered files such as git-lfs can show as modified, and the work is bounded (20,000 entries, 8 MiB per file, 128 MiB in total). Open question 1 (§10) is settled by this.
   - `forge diff` runs git through `forge.execution.git`. It resolves git only from absolute `PATH` entries outside the workspace and passes `-c core.fsmonitor=false`, an empty program for every filter driver defined outside global and system configuration, `--no-ext-diff --no-textconv`, `--no-pager` and `GIT_NO_LAZY_FETCH=1`. Global filters such as git-lfs keep working.
   - Tests (T-MAL-03): `backend/tests/test_git_config_execution.py`. A positive control shows that plain `git diff` runs the repository's fsmonitor, clean-filter and external-diff programs. Then the scanner, a full scan and `forge diff` (including a `filter.<x>.process` driver) are shown to run none of them, and the scanner is shown to start no process at all. Change detection is checked against `git diff --name-only` for each `core.autocrlf` mode. Seven of these tests fail on the previous code.
   - Not covered: commands approved through `forge run`/`run_command` still run git with the repository's configuration. That is what the sandbox (M6.2) is for.
2. **A-2 (Windows, done 2026-12-30):** `execution/windows_job.py` wraps a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` and `DIE_ON_UNHANDLED_EXCEPTION`, without `BREAKAWAY_OK`, through `ctypes`. `CommandRunner` starts the command with `CREATE_SUSPENDED`, assigns it, then resumes its thread, so there is no window in which it runs uncontained. If the job cannot be created or assigned, the command is refused (assignment failure kills the still-suspended process, so it never runs). The command ends when its own process exits: the job is then terminated, ending anything it left behind. Timeout and cancellation terminate the job, and the OS closes the job if Forge dies. `taskkill` is no longer used. The active-process limit was left out.
   - Found while testing: asyncio's `Process.wait()` returns only after the process exits **and** both pipes close, so a grandchild holding stdout delayed the job termination until it exited. The runner now detects the exit from `returncode`, then terminates the job. Output reading after a command ends is also bounded (5 s, keeping what was read and marking it truncated), which removes an indefinite wait on POSIX too.
   - Nested jobs: a venv's `python.exe` launcher puts the interpreter in its own job that permits silent breakaway. A `CREATE_BREAKAWAY_FROM_JOB` request then succeeds but only leaves that inner job; Windows stops at Forge's job, which refuses breakaway. Verified by checking membership against Forge's job handle.
   - Behaviour change: on Windows, a command that starts a background process (a dev server, a daemon) now has it stopped when the command returns.
   - Tests (T-PR-08, T-PR-05 for the host backend): `backend/tests/test_process_containment.py`. A grandchild writes a marker after 4 s, and the marker must never appear: detached grandchild after a normal exit; breakaway attempt; grandchild holding the output pipe (the runner must also return before the grandchild's delay); timeout; cancellation; the Forge process killed with `TerminateProcess`; job creation refused (no process started); assignment refused (the suspended command never runs). Six fail on the previous runner. The old Windows tree test in `test_execution.py` was removed: its `os.kill(pid, 0)` liveness check calls `TerminateProcess` on Windows, so it killed the child itself and could not detect a leak.
   **A-2 (Linux and macOS, done 2026-12-30):** same lifecycle as Windows using the process group the command already leads (`start_new_session`). When its own process exits, the group gets SIGKILL; on timeout or cancellation, SIGTERM then SIGKILL after 1 s. Previously, after a normal exit the runner waited for the pipes and never signalled the group, so a background child with redirected output survived. Every wait is now bounded: no path awaits `Process.wait()` without a limit, and if a pipe is still held after the drain limit, the runner closes its end.
   - Still not contained on Linux and macOS: a process that leaves the group (`setsid`, double fork), and anything left when Forge itself is killed. Options considered and not taken in M6.1: a cgroup v2 scope per command (needs systemd user sessions with delegation, often missing in containers, CI and WSL) and `PR_SET_CHILD_SUBREAPER` (changes orphan handling for the whole Forge process). macOS has neither. All three are covered by the M6.2 sandbox.
   - The tests for the normal-exit, pipe-holding, timeout and cancellation cases are cross-platform: on Windows the grandchild is fully detached, and on Linux and macOS it is an ordinary background child. POSIX-only tests: a grandchild ignoring SIGTERM is still ended after the command exits, and a `setsid` grandchild (T-PR-09) cannot hold the runner past the drain limit. That last test also asserts that the grandchild survives, so the documented limit is checked.
3. **A-6 (done, 2026-12-30):** `execution/contained.py` `run_contained` is the synchronous form of the `CommandRunner` lifecycle (a Job Object on Windows, the process group on Linux and macOS; the tree is ended once the process exits or times out; output reads are bounded; containment failure refuses the run with `OSError`, which every caller already handles). The three runners now call it, with their names, signatures and results unchanged so existing test stubs still apply: `coding_benchmark._run_bounded_command` (EP-5/EP-6 fixture checks), `coding_benchmark._bounded_process` (Docker CLI calls in the EP-7 verifier) and `behavioural._bounded_run` (the EP-8 local hidden-check harness and the EP-7 batch run). Before, each killed only its direct child on timeout and nothing after a normal exit. Tests (T-PR-10) in `backend/tests/test_process_containment.py`: each runner with a leftover grandchild (all three fail on the previous code), timeout, a grandchild holding the pipe, output bounds, Windows job refusal and assignment refusal, and the POSIX `setsid` limit. This contains processes; it does not isolate them. EP-6 and EP-8 still run model-written code on the host (A-3), which M6.3 moves to the sandbox.
4. **Label the host backend (done, 2026-12-30):** both command approval prompts (`forge run` and the agent's `run_command`) now go through one function, `cli.confirm_command`, which prints "Not sandboxed: commands run with your user account's access to files, the network and credentials, and can run any code in this repository." before asking. The autonomous-mode warning adds the same line when `run_command` runs without approval. No behaviour change. Tests: `test_run_command_shows_exact_proposal_and_requires_approval` and `test_autonomous_warning_says_commands_are_not_sandboxed` in `backend/tests/test_cli.py`.
5. **A-9 (done, 2026-12-30):** T-LN-06 in `backend/tests/test_windows_junctions.py`, using junctions made as `mklink /J` makes them (no privilege needed). Reads and writes through a junction to a directory outside the workspace, or to `.git`, were already refused by the resolve-and-contain checks, and nothing outside changed; those tests pass on the previous code and pin it. Treating junctions as plain directories did fail elsewhere, because `Path.is_symlink()` and `os.path.islink()` are False for them and `os.walk`, `Path.rglob` and `DirEntry.is_dir(follow_symlinks=False)` descend into them:
   - A write through a junction to another directory inside the workspace succeeded, where the same write through a symlink is refused.
   - Listing, search and the repository scanner descended into junctions. One junction back to the workspace root repeated every file 64 times, up to the Windows path length limit (7 s for a one-file scan, and more junctions multiply it).
   - Checkpoint path validation and rollback accepted paths through a junction.
   - The benchmark state capture read files through a junction a fixture command had planted, including outside the fixture.

   Fix: `context.workspace.is_link()` (a symlink or a junction) replaces the symlink checks in all of these, so junctions are handled exactly as symlinks: writes through them are refused, walks do not descend into them, reads still resolve and must land inside the root. Five of the ten tests fail on the previous code. POSIX has no junctions; bind mounts there are outside Forge's control, as in §3.

### M6.2: Docker sandbox backend, opt-in (see §8)

1. **Backend and image (done, 2026-12-30):**
   - `execution/models.py` holds the shared models (`BackendCapabilities`, `ResourceLimits`, `SandboxUnavailableError`; the proposal now carries the backend that will run it, and the result carries `backend`, `oom_killed` and `cleanup_errors`).
   - `CommandRunner` keeps every check it had (argument limits, the executable allowlist, cwd containment, approval) and delegates execution to an `ExecutionBackend`. The backend's preflight runs **before** approval, so an unavailable sandbox is refused without asking, and the prompt can show what will enforce the run. `HostBackend` is the previous execution code, unchanged and still the default.
   - `execution/docker_sandbox.py` is `DockerSandboxBackend`: the §4.7 flags and the §4.3 mounts (`.git` read-only, `.forge` an empty tmpfs, each credential file masked by an empty read-only file and each credential directory by a read-only tmpfs, refusal above 256 masks or 100,000 walked entries), the §4.6 environment with no passthrough, `network=none`, default limits, and at most two concurrent runs. It runs the exact image ID resolved by preflight (shown for approval), refuses an image without the `org.forge.sandbox=1` label or that differs from a configured pin, and never pulls. A run is `docker create` then `docker start --attach`, so the timeout runs from the start, as on the host. The container is removed by name on every path (timeout, cancellation, the docker client dying, errors), a failure to remove it is reported in `cleanup_errors`, and `timeout -s KILL` inside the container ends the command 10 s after its timeout if Forge itself dies (the stopped container remains until removed, by the M6.3 sweep).
   - `deploy/sandbox/Dockerfile`: the pinned `python:3.12-slim` base of `backend/Dockerfile` with git, Node 20 and npm from Debian, and uv, pytest and ruff at the versions in `backend/uv.lock`. Built locally with `docker build -t forge-sandbox:latest deploy/sandbox`.
   - Tests: `backend/tests/test_docker_sandbox.py`. Unit tests without Docker for T-POL-01, 03 and 04, T-ESC-06, T-FS-10, the argument list (every hardening flag present, no weakening flag, the constructed environment) and the refusals. With `FORGE_SANDBOX_TEST=1`, 21 acceptance tests (22 with step 2's) run real containers against planted canaries: T-FS-01 to 08, T-LN-01, T-NET-01 to 05, T-PR-01 to 04 and 06, T-RL-01, 02 and 04, T-ESC-01 and 02, T-ENV-01, T-MAL-01 and T-MAL-04. All pass on Windows 11 Docker Desktop (T-LN-01 is skipped there without symlink privilege) and run in the CI Docker job, which fails on any skip. Removing the network restriction, the read-only `.git` mount or the masks makes the corresponding tests fail; T-MAL-04 trusts the directory explicitly, because git's ownership check would otherwise refuse the repository and pass the test without the mount.
   - Found while testing: on Docker Desktop the uid does not protect `.git`, as recorded in §4.3; the read-only mount does.
2. **Selection and approval (done, 2026-12-31):**
   - `execution/selection.py` reads the §4.10 configuration. The global `~/.forge/config.json` takes `execution.backend` and `execution.sandbox.image` / `image_id` (a pin). The project `.forge/config.json` may select `docker`; selecting `host` there, or any other execution setting, is ignored with a warning (§4.11 invariant 3). `--sandbox host|docker` on `forge run` and `forge -p --agent` overrides both, as the user's explicit choice for that run. The default stays `host`.
   - Fail closed: an unknown backend name in either file or the flag, a malformed `execution` section, or an image reference that is not a plain local name (it is a docker CLI argument, so it may not start with `-`) or a pin that is not a full `sha256:` ID is an error, never the host. An unreadable config file selects nothing, as for the policy loader, and the prompt still says which backend runs. `limits` and `env_passthrough` are not configurable yet; they are reported as ignored, not applied.
   - The approval prompt shows only what the proposal's backend reported in preflight: `Sandbox: docker container`, the image and its ID, `Network: none`, the limits, and that the command can change workspace files, which are not checkpointed. Host runs keep the not-sandboxed notice. The autonomous warning names the backend in the same way.
   - `forge -p --agent` with docker preflights once before the model is called, and stops if the sandbox is unavailable. A refused command says that Forge does not fall back to the host and how to choose it (`--sandbox host`).
   - Agent statuses: a refusal is `sandbox_unavailable` (nothing ran; existing consumers already treat unknown statuses as not run). An out-of-memory kill keeps `nonzero_exit`, because the command ran and may have changed files, and the agent's recovery logic depends on that; the tool output says `oom_killed=true`. `forge run` reports an out-of-memory kill and any `cleanup_errors`.
   - Not done here: the HTTP API still cannot execute commands and is unchanged. Session outcomes do not record the backend yet (M6.3).
   - Tests: `backend/tests/test_sandbox_selection.py` (33, no Docker) covers selection, tighten-only project config, the fail-closed cases, the prompt, refusal with no host process and no prompt, the agent's early refusal before any model call, and the two statuses. `backend/tests/conftest.py` keeps a developer's real global execution config out of every test. One more acceptance test drives `forge run` through a project config that selects docker, against the real image. Checked by hand with Docker Desktop stopped: `forge run --sandbox docker` and `forge -p --agent --sandbox docker` both refuse.

### M6.3: Integration and audit
1. **Session outcomes record the backend (done, 2026-12-31):**
   - `CommandProposal` gains a `run_id` (32 hex digits, new for every proposal). `CommandRunner` stamps `run_id`, `backend`, `isolation` and `image_id` from the approved proposal onto every `CommandResult`, so the record does not depend on what a backend chooses to report. `DockerSandboxBackend` names the container `forge-exec-<run_id>` and labels it with the same ID, and refuses a malformed ID before any Docker call.
   - `ToolResult` and `AgentToolOutcome` carry `command_backend`, `command_isolation`, `command_image_id` and `command_run_id`. None of them is sent to the model. `run_command` fills them for every outcome. A run records all four. A denial records the proposal's backend, isolation and image, but no run ID. A command that was approved but failed to start keeps its run ID, which the logs and any container label carry. An unavailable sandbox records only the selected backend.
   - The CLI's `agent_tool` session outcome for `run_command` is `{name, ok, status, backend, isolation, image_id, run_id}`: never the arguments or the output. Other tools keep `{name, ok}`. `forge sessions show` lists recorded commands. Sessions written before this change show `backend not recorded`. The HTTP API stores no tool outcomes and is unchanged.
   - Found and fixed: `ToolDispatcher` rebuilt each `ToolResult` field by field, so any new field was silently dropped between the tool and the agent loop. It now copies the whole result and sets only the call ID.
   - Tests: `backend/tests/test_session_command_backend.py` (17). The runner stamps host and sandboxed results; each proposal has its own ID; a malformed ID is refused before any process starts. The tool records runs, autonomous runs, denials, unavailable sandboxes and start failures. The CLI stores host, sandboxed and denied commands without arguments or output, and `sessions show` displays them. The acceptance test T-ESC-01 now also checks that the running container's name and label carry the result's run ID.
2. **Audit events (done, 2026-12-31):**
   - `execution/audit.py`. `CommandRunner` emits `command_started` after approval and `command_finished` on every path out of the backend, on the `forge.execution` logger, so both backends and any later one are audited the same way. Start: `run_id`, `task_id` (the session ID when there is one), `backend`, `isolation`, `image_id`, `network`, `limits`, `executable`, `argc`, `argv_sha256`, `cwd`, `timeout_seconds`, `approval`. End: `status` (`completed`, `timed_out`, `oom_killed`, `start_failed`, `cancelled`, or `failed` for an unexpected error), `duration_ms`, and for a run that returned a result `exit_code`, `oom_killed`, `stdout_bytes`, `stderr_bytes`, `output_truncated`, `cleanup_ok`, `cleanup_errors`. A start event with no end event means Forge itself stopped during the run.
   - A refusal before approval (an unavailable sandbox) is `command_refused` with the backend and reason. A denial keeps `command_denied`, which now also names the backend and task, and has no start event.
   - `approval` is `autonomous_grant` when the policy did not require approval, otherwise `interactive_approved` (the approval callback said yes). The `run_command` tool supplies it and the task ID through a context variable (`audit_context`), not new `run()` arguments, so command runners injected into the agent keep their call signature.
   - Each event's fields are in the message as `key=value` text and in the record's `execution` attribute, which `JsonLogFormatter` now emits as a JSON object. Never the arguments or the output: `argv_sha256` correlates runs but does not hide a short, guessable command line. Every event is INFO, so the CLI, which installs no log handler, prints nothing new; the events are written only where logging is configured.
   - Not done: after a start failure or cancellation the end event has no `cleanup_errors`; the Docker backend still logs `sandbox_cleanup_failed` itself on those paths.
   - Tests: `backend/tests/test_execution_audit.py` (17). The design fields on start and end; no arguments or output in the text or the JSON form, including a real host run; end status for timeout, out-of-memory kill, nonzero exit, start failure and cancellation; failed cleanup and truncation; no start event for a denial or a refusal; `interactive_approved` and `autonomous_grant` through the tool, with the task ID; the context reset; the JSON formatter.
3. **Post-run change summary (done, 2026-12-31):**
   - `execution/changes.py`. `CommandRunner` snapshots the workspace before and after every command on any backend, in a worker thread, and sets `CommandResult.changes` to a `ChangeSummary`: added, modified and deleted paths (capped at 200 together, full counts kept, `truncated`) and `outside_links`. A file counts as changed when its size or modification time differs; contents are not read, so a same-size rewrite within the file system's timestamp resolution is missed. Links are recorded, never followed.
   - Not walked or reported: the directories Forge never reads (`.git`, `.forge`, `node_modules`, `.venv`, ...) and credential directories and files, so credential paths stay out of what the model sees. On the host backend, changes outside the workspace are not seen at all.
   - A snapshot never stops a run. Above 100,000 entries, or if a directory cannot be read, the summary is marked unavailable with the reason, and the audit counts are `null`, not 0.
   - Who sees it: the model, as a short list in the `run_command` output, capped at 1,500 characters so the result stays inside the tool content limit with full stdout and stderr; `forge run`, after the output, in red when there are outside links; the session record and `forge sessions show`, as `changed_path_count` and `outside_link_count` only; the `command_finished` audit event, as the same two counts.
   - Found while testing (Windows, Docker Desktop): a symlink created inside the container appears on the host as a WSL reparse point (`IO_REPARSE_TAG_LX_SYMLINK`), not a symlink or junction. Python's link checks are False for it and Windows programs cannot open it. Forge's `Workspace` already refuses to read or write through one (checked in T-LN-03), so the agent cannot follow it. Windows cannot read its target, so the summary flags every such new link in `outside_links`, including one that points inside the workspace.
   - Not done: T-RL-06 (a 2 GiB write reported after a timeout) is not added. Checkpointing command changes remains a separate later item.
   - Tests: `backend/tests/test_change_summary.py` (18; four need symlink privilege and run on Linux CI). Added, modified, deleted and same-size rewrites from real host commands; ignored and credential paths; new, dangling, existing and retargeted outside links; links not followed; a Windows junction; the 200 cap; an over-large workspace still runs, with the summary unavailable; the text budget; the model output inside 64,000 characters with full output and 300 long paths; the audit counts, `null` when unavailable; `forge run`. In `test_docker_sandbox.py`, T-FS-08 now checks the summary, and the new T-LN-03 creates absolute, relative and inner links in a real container, checks `outside_links` on Linux and Windows, and checks that the host `Workspace` refuses to read or write through them and the canary is unchanged.
4. **Leftover-container sweep (done, 2026-12-31):**
   - Every sandbox container is labelled `forge.exec.owner=<id>`. The ID is this installation's, created once in `~/.forge/sandbox-owner` (exclusive create, so concurrent first runs agree on one ID). If the file cannot be read or written, or holds anything other than an ID, it is left alone and a per-process ID is used; that is logged, because containers left by that process are not reclaimed later.
   - `DockerSandboxBackend.reclaim` removes a container only when it carries the `forge.exec=1` label and this installation's owner label, is named `forge-exec-<32 hex>`, is not a run in progress in this process, and was created more than `RECLAIM_MIN_AGE_SECONDS` (600 s: the 300 s timeout ceiling, the 10 s watchdog and a wide margin) ago. Age is measured by the daemon's clock (`docker info` `SystemTime` against the container's `Created`), so a host and VM clock difference cannot make a live run look old. That age rule is what keeps concurrent Forge processes of the same installation from removing each other's live runs. Containers of another owner are never touched. Containers without an owner label (made before this change, or elsewhere) are counted and left alone, because on a shared daemon they may be another user's.
   - When: once per backend, on its first preflight that passes the image checks. **Deviation from §4.7:** not at CLI and API startup. A sweep at every CLI start would call Docker for users of the host backend; the API cannot run commands, so it never creates sandbox containers, and a sweep there would only add a Docker dependency to API startup.
   - The sweep never refuses or delays a run beyond its Docker calls: every failure (listing, daemon time, inspection, removal) is reported in a `ReclaimReport` and the run goes ahead. `forge run` and `forge -p --agent` print what was removed, what could not be checked or removed, and how many unlabelled containers were left alone, with the commands to list and remove them.
   - Tests: `backend/tests/test_sandbox_reclaim.py` (23). Unit tests with a fake Docker CLI: the owner ID (created once, a concurrent creator wins, an unexpected or unwritable file gives an ephemeral ID and is not overwritten), the owner label on every container, removal of only this installation's old and correctly named containers, live runs kept, the daemon clock rather than the host clock, the threshold, failed listing, failed daemon time, a failed removal reported while the rest go ahead, a container gone before inspection, an unexpected error, the sweep running once, a failing sweep not refusing the run, no sweep when the image is unavailable, and the CLI report. With `FORGE_SANDBOX_TEST=1`, against real containers: the sweep removes only this installation's leftover (not a live one, another owner's or an unlabelled one), and T-PR-05: a separate Forge process is killed mid-run, its container is still there, and the next backend's first preflight removes it. Both use a zero age threshold. The CI sandbox job now runs this file too, and fails on any skip.
5. **Evaluation (done, 2026-12-31; closes A-3):**
   - EP-6: `run_live_coding_benchmark` takes a `command_backend`, and each task's agent gets a `CommandRunner` on it in the fixture. `forge evaluate-coding --live` gains `--sandbox host|docker`. With `--verify-container` (Docker is already required) the default is `docker`; otherwise the configured backend, so the default without it stays the host. A sandboxing backend is preflighted once, before any checkpoint or provider call, and an unavailable one stops the run with the no-fallback hint. The CLI says before the run where the agent's commands run. The report gains `command_execution` (backend, isolation, image ID, network). A sandboxed run puts `command_backend` and `command_image_id` in the checkpoint configuration, which resume compares exactly, so a run never mixes backends or images. A host run adds neither key, so checkpoints from before this change still resume on the host. A `--verify-container` run started before this change resumes only with `--sandbox host`, and the CLI says so.
   - Scoring was checked and runs nothing on the host for live runs: `evaluate_attempt_record` scores from the agent's command records, and the container verifier (EP-7) reruns the dataset checks. The dataset checks still run on the host (EP-5) only in the reference suite, against the reference solutions.
   - EP-8: **the design's finding was broader than the code.** `run_hidden_checks_locally` has one caller, the reference suite, and it runs only the dataset's reference solutions. Live `m5-coding-3` runs already require `--verify-container`, and rescoring uses the container. So no `--unsandboxed-hidden-checks` flag was added: no CLI path sends model output there. Instead the function refuses unless the caller passes `trusted_reference=True`, so a future caller cannot send it a model-written snapshot by default.
   - Tests: `backend/tests/test_evaluation_sandbox.py` (16). The agent gets a runner on the selected backend and the report and checkpoint record it; an unavailable sandbox stops the run with no provider call, agent or checkpoint; the host default adds no configuration keys; resuming a host run on the sandbox is refused; the CLI's choice for each flag combination; refusal with no fallback; `--sandbox` without `--live`; the resume hint; the local runner refuses an unvouched snapshot and starts no process; the reference suite still scores locally. With `FORGE_SANDBOX_TEST=1`: every acceptance and regression check of `m5-coding-2` and `m5-coding-3` passes in the real sandbox with its reference solution (the sandbox image runs what live agents run), and a script in a benchmark fixture cannot read a host canary or reach the network. Added to the CI sandbox job.
   - Not done: the M5 verifier (EP-7) keeps its own container flags and the `forge-backend` image; moving it onto `DockerSandboxBackend` is not part of this step.
- Proposal for review: autonomous `run_command` grants require a sandboxing backend (§4.11 item 5).

### M6.4: Network and dependencies (separate design review)
- `egress_allowlist` through a filtering proxy for package registries.
- Read-only dependency cache mounts (uv, npm), populated on the host by the user.
- Copy-in/copy-out mode for repositories with many sensitive files or where command writes must be approved.

### M6.5: Additional backends
- Rootless Podman adapter and gVisor runtime option on Linux, each gated on the full acceptance matrix.
- Evaluate bubblewrap for Linux CI and servers.

### M6.6: Release readiness
- Make the CI sandbox acceptance job required (with the branch protection still pending from F-05).
- Update `SECURITY.md`, `ARCHITECTURE.md` and `DEVELOPMENT.md` with the boundary, the support table (§9) and the residual risks.
- Consider making `docker` the default **only when available**, with a visible notice and `--sandbox host` as the opt-out. Separate decision. Not assumed by this plan.

---

## 8. Recommended smallest safe M6.2

**Goal:** a user can run a single approved command inside a hardened, network-less container whose boundary is proven by adversarial tests on Linux CI and on Windows Docker Desktop, without any change to existing defaults.

**In scope:**
1. `execution/models.py` (`ExecutionRequest`, `ExecutionResult`, `BackendCapabilities`, `ResourceLimits`, statuses) and `execution/broker.py`. `CommandRunner` keeps all its validation and delegates execution to the broker. `HostBackend` wraps today's `_execute` unchanged (plus the M6.1 Job Object).
2. `execution/docker_backend.py`: the exact flag set of §4.7; mount policy of §4.3 (`.git` read-only, `.forge` tmpfs, sensitive-file masks, refusal above 256 masks); constructed environment of §4.6 with **no passthrough at all** in M6.2; fixed default limits; `network=none` only; kill+rm on timeout, cancellation and client death; `OOMKilled` detection; cleanup errors surfaced; per-process concurrency cap (default 2).
3. `deploy/sandbox/Dockerfile`: a pinned base, toolchain matching the allowlist, non-root. Digest checked before every run.
4. Selection: `forge run --sandbox docker` and `-p --agent --sandbox docker`, plus global config `execution.backend`. Project config can select `docker` only. **Default remains `host`.** No automatic fallback. Unavailable means refused.
5. Approval prompt shows backend, isolation, image digest, `network: none` and limits. Host runs say `UNSANDBOXED`.
6. Tests: T-FS-01…08, T-LN-01…05, T-NET-01…05, T-PR-01…04 and 06–07, T-RL-01…04, T-ESC-01…02 and 06, T-ENV-01, T-MAL-01, T-MAL-04, T-POL-01…06. Run in the existing Docker CI job and documented for Windows local runs.

**Out of scope for M6.2:** network allowlists, dependency installs and caches, environment passthrough, copy-in mode, API exposure, changing defaults, the autonomous-mode tightening, Linux-native and Windows-native backends, startup sweep (M6.3; the watchdog in §4.7 bounds leaks in the meantime), and checkpointing command changes.

**Why this is the smallest safe step:**
- It adds a real OS boundary for users who opt in, and changes nothing for anyone else. That satisfies "do not break CLI/API behaviour" and keeps the Windows workflow usable.
- It reuses a flag set Forge already runs in its verifier and that was probed on the development machine.
- It fails closed and never upgrades its own claims: the backend is called "isolated" only for the properties its tests prove on both platforms.

**Prerequisite:** M6.1 items 1 and 2 (A-1, A-2) should land first. Otherwise a sandboxed `pytest` still runs next to an unapproved `core.fsmonitor` path in Forge's own scanner and leaves host-side orphans on the default backend.

---

## 9. Platform support and fallback behaviour

| Platform | `docker` backend | `host` backend | Notes |
|---|---|---|---|
| Windows 10/11 with Docker Desktop (WSL2) | **Supported (M6.2 target).** Tested on Windows 11 Home. | Supported, unsandboxed. Job Object containment from M6.1. | Bind-mount I/O slower than native. uid permissions not enforced on mounts (mount mode is). VM is not an extra boundary. |
| Windows without Docker Desktop | **Unsupported.** Refused with `sandbox_unavailable`. | Supported, unsandboxed | No native Windows isolation backend is planned. Windows Sandbox is unavailable on Home editions. AppContainer is not planned. |
| Windows with Docker Engine inside a WSL2 distro (no Desktop) | Unsupported in M6.2 (path translation for `E:\` mounts not handled) | Supported, unsandboxed | May be added later |
| Linux with Docker Engine (rootful) | Supported | Supported, unsandboxed. `setsid` children not contained. | Docker group access is root-equivalent. Recommend rootless. |
| Linux with rootless Docker | Expected to work. Must pass the acceptance suite before being listed as supported. | Supported | |
| Linux with Podman | Unsupported until M6.5 | Supported | |
| macOS with Docker Desktop | Expected to work. Not tested. Not listed as supported until the suite passes. | Supported, unsandboxed | |
| Workspaces on network shares, WSL `\\wsl$` paths, `.git` worktree files | Unsupported (refused or git fails inside, §4.3) | Supported | |
| ARM64 hosts | Requires a native-arch sandbox image | Supported | |
| HTTP API | No execution, unchanged | No execution, unchanged | Any future API execution must require a sandboxing backend |

**Fallback rule (all platforms):** a selected sandboxing backend that is unavailable causes refusal, never silent host execution. Host execution happens only when the host backend is the configured default or the user passes `--sandbox host`, and it is always labelled unsandboxed.

---

## 10. Open questions for review

1. ~~Should M6.1 drop git dirty and modified-file metadata from API-triggered scans?~~ Settled in M6.1: kept, but computed in-process with no git process (§7).
2. Is a read-only `.git` acceptable to users who expect the agent to run `git commit`? The alternative is a host-only allowlist of git subcommands with separate approval.
3. Default resource limits (1 CPU, 1 GiB, 256 PIDs): sufficient for typical test suites in the target repositories?
4. Should the M6.3 autonomous tightening (§4.11 item 5) be applied, given that it changes `autonomous` behaviour for host-backend users?
5. Is the 256-mask ceiling the right trade-off, or should M6.2 instead refuse to run in any workspace containing sensitive files until copy-in mode exists?
